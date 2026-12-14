/*
 * GlassActAudioDriver.c
 *
 * Output-only Core Audio `AudioServerPlugIn` (`GlassActAudio.driver`) for
 * Glass Act macOS Host surround capture (2.0 Stereo, 5.1 MPEG_5_1_A,
 * 7.1 MPEG_7_1_C at 48 kHz Float32).
 *
 * Key invariants:
 * - ZERO input streams (`kAudioStreamPropertyDirection == 0` output only,
 *   empty input stream list, `CanBeDefaultDevice(input) == 0`) so macOS never
 *   creates a fake microphone and never triggers Microphone TCC prompts.
 * - Hidden by default on `Initialize()` (`kAudioPlugInPropertyDeviceList` is
 *   empty until Glass Act Host activates it via `kGlassActAudioPropertyConfig`).
 * - Real-time IO callbacks (`GetZeroTimeStamp`, `BeginIOOperation`,
 *   `DoIOOperation`, `EndIOOperation`) never block, lock mutexes held by
 *   property calls, or allocate memory.
 * - Host captures discrete multichannel audio directly from macOS's mix engine
 *   via Core Audio Process Tap targeting this device's output stream; `WriteMix`
 *   is an O(1) no-op sink.
 * - Per-instance heap state (no mutable global singletons) so unit tests can
 *   instantiate and tear down independent driver instances under ASan.
 */

#include "glassact_audio_driver.h"

#if defined(__APPLE__) && TARGET_OS_OSX

#include <dispatch/dispatch.h>
#include <mach/mach_time.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    kGlassActConfigAction_SetChannels = 1
};

typedef struct GlassActAudioDriver {
    /* Must remain the first member so `AudioServerPlugInDriverRef` points here. */
    AudioServerPlugInDriverInterface *interface;

    _Atomic uint32_t refCount;
    os_unfair_lock stateLock;
    dispatch_queue_t notifyQueue;

    AudioServerPlugInHostRef host;
    bool disposed;

    bool deviceVisible;
    uint32_t activeChannels;   /* 2, 6, or 8 */
    uint32_t pendingChannels;  /* pending config change while visible */
    uint32_t ioClientCount;

    Float64 hostTicksPerFrame;
    _Atomic uint64_t anchorHostTime;
    _Atomic uint64_t clockSeed;
} GlassActAudioDriver;

static inline GlassActAudioDriver *DriverFromRef(void *inDriver) {
    return (GlassActAudioDriver *)inDriver;
}

static inline bool IsValidChannelCount(int32_t ch) {
    return ch == 2 || ch == 6 || ch == 8;
}

static void FillStreamFormat(AudioStreamBasicDescription *outDesc, uint32_t channels) {
    memset(outDesc, 0, sizeof(*outDesc));
    outDesc->mSampleRate = (Float64)kGlassActAudioSampleRate;
    outDesc->mFormatID = kAudioFormatLinearPCM;
    outDesc->mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagsNativeEndian | kAudioFormatFlagIsPacked;
    outDesc->mBytesPerPacket = (UInt32)(sizeof(Float32) * channels);
    outDesc->mFramesPerPacket = 1;
    outDesc->mBytesPerFrame = (UInt32)(sizeof(Float32) * channels);
    outDesc->mChannelsPerFrame = channels;
    outDesc->mBitsPerChannel = 32;
}

static UInt32 PreferredChannelLayoutByteSize(uint32_t channels) {
    return (UInt32)(offsetof(AudioChannelLayout, mChannelDescriptions)
                    + (size_t)channels * sizeof(AudioChannelDescription));
}

static void FillPreferredChannelLayout(void *outData, uint32_t channels) {
    static const AudioChannelLabel kLabelsStereo[2] = {
        kAudioChannelLabel_Left,
        kAudioChannelLabel_Right,
    };
    static const AudioChannelLabel kLabels51[6] = {
        kAudioChannelLabel_Left,
        kAudioChannelLabel_Right,
        kAudioChannelLabel_Center,
        kAudioChannelLabel_LFEScreen,
        kAudioChannelLabel_LeftSurround,
        kAudioChannelLabel_RightSurround,
    };
    static const AudioChannelLabel kLabels71[8] = {
        kAudioChannelLabel_Left,
        kAudioChannelLabel_Right,
        kAudioChannelLabel_Center,
        kAudioChannelLabel_LFEScreen,
        kAudioChannelLabel_LeftSurround,
        kAudioChannelLabel_RightSurround,
        kAudioChannelLabel_RearSurroundLeft,
        kAudioChannelLabel_RearSurroundRight,
    };

    const AudioChannelLabel *labels = kLabelsStereo;
    if (channels == 6) {
        labels = kLabels51;
    } else if (channels == 8) {
        labels = kLabels71;
    }

    UInt32 totalBytes = PreferredChannelLayoutByteSize(channels);
    memset(outData, 0, totalBytes);

    AudioChannelLayout *layout = (AudioChannelLayout *)outData;
    layout->mChannelLayoutTag = kAudioChannelLayoutTag_UseChannelDescriptions;
    layout->mChannelBitmap = 0;
    layout->mNumberChannelDescriptions = channels;
    for (uint32_t i = 0; i < channels; ++i) {
        layout->mChannelDescriptions[i].mChannelLabel = labels[i];
        layout->mChannelDescriptions[i].mChannelFlags = 0;
    }
}

typedef struct NotifyPropertiesContext {
    GlassActAudioDriver *driver;
    AudioObjectID objectID;
    UInt32 count;
    AudioObjectPropertyAddress addresses[4];
} NotifyPropertiesContext;

static void NotifyPropertiesAsyncFn(void *rawCtx) {
    NotifyPropertiesContext *ctx = (NotifyPropertiesContext *)rawCtx;
    GlassActAudioDriver *driver = ctx->driver;

    os_unfair_lock_lock(&driver->stateLock);
    AudioServerPlugInHostRef host = driver->disposed ? NULL : driver->host;
    os_unfair_lock_unlock(&driver->stateLock);

    if (host != NULL && host->PropertiesChanged != NULL) {
        host->PropertiesChanged(host, ctx->objectID, ctx->count, ctx->addresses);
    }
    free(ctx);
}

static void DispatchPropertiesChanged(GlassActAudioDriver *driver,
                                      AudioObjectID objectID,
                                      UInt32 count,
                                      const AudioObjectPropertyAddress *addresses) {
    if (driver->notifyQueue == NULL || count == 0 || count > 4) {
        return;
    }
    NotifyPropertiesContext *ctx = (NotifyPropertiesContext *)malloc(sizeof(*ctx));
    if (ctx == NULL) {
        return;
    }
    ctx->driver = driver;
    ctx->objectID = objectID;
    ctx->count = count;
    memcpy(ctx->addresses, addresses, (size_t)count * sizeof(AudioObjectPropertyAddress));
    dispatch_async_f(driver->notifyQueue, ctx, NotifyPropertiesAsyncFn);
}

typedef struct RequestConfigChangeContext {
    GlassActAudioDriver *driver;
    UInt64 action;
    uint32_t channels;
} RequestConfigChangeContext;

static void RequestConfigChangeAsyncFn(void *rawCtx) {
    RequestConfigChangeContext *ctx = (RequestConfigChangeContext *)rawCtx;
    GlassActAudioDriver *driver = ctx->driver;

    os_unfair_lock_lock(&driver->stateLock);
    AudioServerPlugInHostRef host = driver->disposed ? NULL : driver->host;
    os_unfair_lock_unlock(&driver->stateLock);

    if (host != NULL && host->RequestDeviceConfigurationChange != NULL) {
        host->RequestDeviceConfigurationChange(
            host,
            kGlassActAudioObjectID_Device,
            ctx->action,
            (void *)(uintptr_t)ctx->channels
        );
    }
    free(ctx);
}

static void DispatchRequestConfigChange(GlassActAudioDriver *driver,
                                        UInt64 action,
                                        uint32_t channels) {
    if (driver->notifyQueue == NULL) {
        return;
    }
    RequestConfigChangeContext *ctx = (RequestConfigChangeContext *)malloc(sizeof(*ctx));
    if (ctx == NULL) {
        return;
    }
    ctx->driver = driver;
    ctx->action = action;
    ctx->channels = channels;
    dispatch_async_f(driver->notifyQueue, ctx, RequestConfigChangeAsyncFn);
}

static CFDictionaryRef CopyConfigDictionary(bool visible, uint32_t channels, bool ioRunning) {
    const void *keys[5] = {
        CFSTR(kGlassActAudioConfigKeyActive),
        CFSTR(kGlassActAudioConfigKeyChannels),
        CFSTR(kGlassActAudioConfigKeyVersion),
        CFSTR(kGlassActAudioConfigKeyDeviceUID),
        CFSTR(kGlassActAudioConfigKeyIORunning),
    };
    int32_t chVal = (int32_t)channels;
    int32_t verVal = kGlassActAudioConfigProtocolVersion;
    CFNumberRef chNum = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &chVal);
    CFNumberRef verNum = CFNumberCreate(kCFAllocatorDefault, kCFNumberSInt32Type, &verVal);
    if (chNum == NULL || verNum == NULL) {
        if (chNum != NULL) CFRelease(chNum);
        if (verNum != NULL) CFRelease(verNum);
        return NULL;
    }
    const void *values[5] = {
        visible ? kCFBooleanTrue : kCFBooleanFalse,
        chNum,
        verNum,
        CFSTR(kGlassActAudioDeviceUID),
        ioRunning ? kCFBooleanTrue : kCFBooleanFalse,
    };
    CFDictionaryRef dict = CFDictionaryCreate(
        kCFAllocatorDefault,
        keys,
        values,
        5,
        &kCFTypeDictionaryKeyCallBacks,
        &kCFTypeDictionaryValueCallBacks
    );
    CFRelease(chNum);
    CFRelease(verNum);
    return dict;
}

/* MARK: - IUnknown */

static ULONG GlassActAudio_AddRef(void *inDriver) {
    GlassActAudioDriver *driver = DriverFromRef(inDriver);
    if (driver == NULL) {
        return 0;
    }
    return atomic_fetch_add_explicit(&driver->refCount, 1, memory_order_relaxed) + 1;
}

static void DrainNotifyQueueNoOp(void *context) {
    (void)context;
}

static ULONG GlassActAudio_Release(void *inDriver) {
    GlassActAudioDriver *driver = DriverFromRef(inDriver);
    if (driver == NULL) {
        return 0;
    }
    uint32_t prev = atomic_fetch_sub_explicit(&driver->refCount, 1, memory_order_acq_rel);
    if (prev == 1) {
        os_unfair_lock_lock(&driver->stateLock);
        driver->disposed = true;
        driver->host = NULL;
        os_unfair_lock_unlock(&driver->stateLock);

        if (driver->notifyQueue != NULL) {
            /* Drain any already-enqueued async notifications before freeing driver. */
            dispatch_sync_f(driver->notifyQueue, NULL, DrainNotifyQueueNoOp);
#if !OS_OBJECT_USE_OBJC
            dispatch_release(driver->notifyQueue);
#endif
            driver->notifyQueue = NULL;
        }
        free(driver);
        return 0;
    }
    return prev - 1;
}

static HRESULT GlassActAudio_QueryInterface(void *inDriver, REFIID inUUID, LPVOID *outInterface) {
    if (inDriver == NULL || outInterface == NULL) {
        return E_POINTER;
    }
    CFUUIDRef requested = CFUUIDCreateFromUUIDBytes(kCFAllocatorDefault, inUUID);
    if (requested == NULL) {
        *outInterface = NULL;
        return E_NOINTERFACE;
    }
    bool match = CFEqual(requested, IUnknownUUID)
        || CFEqual(requested, kAudioServerPlugInDriverInterfaceUUID);
    CFRelease(requested);

    if (match) {
        GlassActAudio_AddRef(inDriver);
        *outInterface = inDriver;
        return S_OK;
    }
    *outInterface = NULL;
    return E_NOINTERFACE;
}

/* MARK: - Basic Operations */

static OSStatus GlassActAudio_Initialize(AudioServerPlugInDriverRef inDriver,
                                         AudioServerPlugInHostRef inHost) {
    GlassActAudioDriver *driver = DriverFromRef(inDriver);
    if (driver == NULL || inHost == NULL) {
        return kAudioHardwareIllegalOperationError;
    }

    mach_timebase_info_data_t tb;
    memset(&tb, 0, sizeof(tb));
    if (mach_timebase_info(&tb) != KERN_SUCCESS || tb.numer == 0 || tb.denom == 0) {
        tb.numer = 1;
        tb.denom = 1;
    }
    Float64 hostClockFrequency = ((Float64)tb.denom / (Float64)tb.numer) * 1000000000.0;

    os_unfair_lock_lock(&driver->stateLock);
    driver->host = inHost;
    driver->deviceVisible = false;
    driver->activeChannels = 2;
    driver->pendingChannels = 2;
    driver->ioClientCount = 0;
    driver->hostTicksPerFrame = hostClockFrequency / (Float64)kGlassActAudioSampleRate;
    os_unfair_lock_unlock(&driver->stateLock);

    atomic_store_explicit(&driver->anchorHostTime, mach_absolute_time(), memory_order_release);
    atomic_store_explicit(&driver->clockSeed, 1, memory_order_release);
    return kAudioHardwareNoError;
}

static OSStatus GlassActAudio_CreateDevice(AudioServerPlugInDriverRef inDriver,
                                           CFDictionaryRef inDescription,
                                           const AudioServerPlugInClientInfo *inClientInfo,
                                           AudioObjectID *outDeviceObjectID) {
    (void)inDriver;
    (void)inDescription;
    (void)inClientInfo;
    (void)outDeviceObjectID;
    return kAudioHardwareUnsupportedOperationError;
}

static OSStatus GlassActAudio_DestroyDevice(AudioServerPlugInDriverRef inDriver,
                                            AudioObjectID inDeviceObjectID) {
    (void)inDriver;
    (void)inDeviceObjectID;
    return kAudioHardwareUnsupportedOperationError;
}

static OSStatus GlassActAudio_AddDeviceClient(AudioServerPlugInDriverRef inDriver,
                                              AudioObjectID inDeviceObjectID,
                                              const AudioServerPlugInClientInfo *inClientInfo) {
    (void)inDriver;
    (void)inClientInfo;
    if (inDeviceObjectID != kGlassActAudioObjectID_Device) {
        return kAudioHardwareBadObjectError;
    }
    return kAudioHardwareNoError;
}

static OSStatus GlassActAudio_RemoveDeviceClient(AudioServerPlugInDriverRef inDriver,
                                                 AudioObjectID inDeviceObjectID,
                                                 const AudioServerPlugInClientInfo *inClientInfo) {
    (void)inDriver;
    (void)inClientInfo;
    if (inDeviceObjectID != kGlassActAudioObjectID_Device) {
        return kAudioHardwareBadObjectError;
    }
    return kAudioHardwareNoError;
}

static OSStatus GlassActAudio_PerformDeviceConfigurationChange(AudioServerPlugInDriverRef inDriver,
                                                               AudioObjectID inDeviceObjectID,
                                                               UInt64 inChangeAction,
                                                               void *inChangeInfo) {
    GlassActAudioDriver *driver = DriverFromRef(inDriver);
    if (driver == NULL || inDeviceObjectID != kGlassActAudioObjectID_Device) {
        return kAudioHardwareBadObjectError;
    }
    if (inChangeAction != kGlassActConfigAction_SetChannels) {
        return kAudioHardwareIllegalOperationError;
    }

    int32_t requestedChannels = (int32_t)(uintptr_t)inChangeInfo;
    if (!IsValidChannelCount(requestedChannels)) {
        return kAudioHardwareIllegalOperationError;
    }

    os_unfair_lock_lock(&driver->stateLock);
    driver->activeChannels = (uint32_t)requestedChannels;
    driver->pendingChannels = (uint32_t)requestedChannels;
    os_unfair_lock_unlock(&driver->stateLock);

    atomic_fetch_add_explicit(&driver->clockSeed, 1, memory_order_acq_rel);

    AudioObjectPropertyAddress changed[1] = {
        {
            .mSelector = kGlassActAudioPropertyConfig,
            .mScope = kAudioObjectPropertyScopeGlobal,
            .mElement = kAudioObjectPropertyElementMain,
        }
    };
    DispatchPropertiesChanged(driver, kGlassActAudioObjectID_PlugIn, 1, changed);
    return kAudioHardwareNoError;
}

static OSStatus GlassActAudio_AbortDeviceConfigurationChange(AudioServerPlugInDriverRef inDriver,
                                                             AudioObjectID inDeviceObjectID,
                                                             UInt64 inChangeAction,
                                                             void *inChangeInfo) {
    GlassActAudioDriver *driver = DriverFromRef(inDriver);
    (void)inChangeAction;
    (void)inChangeInfo;
    if (driver == NULL || inDeviceObjectID != kGlassActAudioObjectID_Device) {
        return kAudioHardwareBadObjectError;
    }
    os_unfair_lock_lock(&driver->stateLock);
    driver->pendingChannels = driver->activeChannels;
    os_unfair_lock_unlock(&driver->stateLock);
    return kAudioHardwareNoError;
}

/* MARK: - PlugIn Property Operations */

static Boolean PlugIn_HasProperty(const AudioObjectPropertyAddress *inAddress) {
    if (inAddress->mElement != kAudioObjectPropertyElementMain) {
        return false;
    }
    switch (inAddress->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
        case kAudioObjectPropertyOwner:
        case kAudioObjectPropertyManufacturer:
        case kAudioObjectPropertyOwnedObjects:
        case kAudioPlugInPropertyDeviceList:
        case kAudioPlugInPropertyTranslateUIDToDevice:
        case kAudioPlugInPropertyResourceBundle:
        case kAudioObjectPropertyCustomPropertyInfoList:
        case kGlassActAudioPropertyConfig:
            return inAddress->mScope == kAudioObjectPropertyScopeGlobal;
        default:
            return false;
    }
}

static OSStatus PlugIn_IsPropertySettable(const AudioObjectPropertyAddress *inAddress,
                                          Boolean *outIsSettable) {
    if (!PlugIn_HasProperty(inAddress)) {
        return kAudioHardwareUnknownPropertyError;
    }
    *outIsSettable = (inAddress->mSelector == kGlassActAudioPropertyConfig) ? true : false;
    return kAudioHardwareNoError;
}

static OSStatus PlugIn_GetPropertyDataSize(GlassActAudioDriver *driver,
                                           const AudioObjectPropertyAddress *inAddress,
                                           UInt32 *outDataSize) {
    if (!PlugIn_HasProperty(inAddress)) {
        return kAudioHardwareUnknownPropertyError;
    }
    switch (inAddress->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
            *outDataSize = sizeof(AudioClassID);
            return kAudioHardwareNoError;
        case kAudioObjectPropertyOwner:
        case kAudioPlugInPropertyTranslateUIDToDevice:
            *outDataSize = sizeof(AudioObjectID);
            return kAudioHardwareNoError;
        case kAudioObjectPropertyManufacturer:
        case kAudioPlugInPropertyResourceBundle:
            *outDataSize = sizeof(CFStringRef);
            return kAudioHardwareNoError;
        case kAudioObjectPropertyOwnedObjects:
        case kAudioPlugInPropertyDeviceList: {
            os_unfair_lock_lock(&driver->stateLock);
            bool visible = driver->deviceVisible;
            os_unfair_lock_unlock(&driver->stateLock);
            *outDataSize = visible ? (UInt32)sizeof(AudioObjectID) : 0;
            return kAudioHardwareNoError;
        }
        case kAudioObjectPropertyCustomPropertyInfoList:
            *outDataSize = sizeof(AudioServerPlugInCustomPropertyInfo);
            return kAudioHardwareNoError;
        case kGlassActAudioPropertyConfig:
            *outDataSize = sizeof(CFPropertyListRef);
            return kAudioHardwareNoError;
        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

static OSStatus PlugIn_GetPropertyData(GlassActAudioDriver *driver,
                                       const AudioObjectPropertyAddress *inAddress,
                                       UInt32 inQualifierDataSize,
                                       const void *inQualifierData,
                                       UInt32 inDataSize,
                                       UInt32 *outDataSize,
                                       void *outData) {
    if (!PlugIn_HasProperty(inAddress)) {
        return kAudioHardwareUnknownPropertyError;
    }
    switch (inAddress->mSelector) {
        case kAudioObjectPropertyBaseClass:
            if (inDataSize < sizeof(AudioClassID)) return kAudioHardwareBadPropertySizeError;
            *(AudioClassID *)outData = kAudioObjectClassID;
            *outDataSize = sizeof(AudioClassID);
            return kAudioHardwareNoError;

        case kAudioObjectPropertyClass:
            if (inDataSize < sizeof(AudioClassID)) return kAudioHardwareBadPropertySizeError;
            *(AudioClassID *)outData = kAudioPlugInClassID;
            *outDataSize = sizeof(AudioClassID);
            return kAudioHardwareNoError;

        case kAudioObjectPropertyOwner:
            if (inDataSize < sizeof(AudioObjectID)) return kAudioHardwareBadPropertySizeError;
            *(AudioObjectID *)outData = kAudioObjectUnknown;
            *outDataSize = sizeof(AudioObjectID);
            return kAudioHardwareNoError;

        case kAudioObjectPropertyManufacturer:
            if (inDataSize < sizeof(CFStringRef)) return kAudioHardwareBadPropertySizeError;
            *(CFStringRef *)outData = (CFStringRef)CFRetain(CFSTR(kGlassActAudioManufacturer));
            *outDataSize = sizeof(CFStringRef);
            return kAudioHardwareNoError;

        case kAudioPlugInPropertyResourceBundle:
            if (inDataSize < sizeof(CFStringRef)) return kAudioHardwareBadPropertySizeError;
            *(CFStringRef *)outData = (CFStringRef)CFRetain(CFSTR(""));
            *outDataSize = sizeof(CFStringRef);
            return kAudioHardwareNoError;

        case kAudioObjectPropertyOwnedObjects:
        case kAudioPlugInPropertyDeviceList: {
            os_unfair_lock_lock(&driver->stateLock);
            bool visible = driver->deviceVisible;
            os_unfair_lock_unlock(&driver->stateLock);
            UInt32 maxItems = inDataSize / (UInt32)sizeof(AudioObjectID);
            UInt32 count = visible ? 1 : 0;
            UInt32 toCopy = count < maxItems ? count : maxItems;
            if (toCopy == 1) {
                *(AudioObjectID *)outData = kGlassActAudioObjectID_Device;
            }
            *outDataSize = toCopy * (UInt32)sizeof(AudioObjectID);
            return kAudioHardwareNoError;
        }

        case kAudioPlugInPropertyTranslateUIDToDevice: {
            if (inDataSize < sizeof(AudioObjectID)) return kAudioHardwareBadPropertySizeError;
            if (inQualifierDataSize != sizeof(CFStringRef) || inQualifierData == NULL) {
                return kAudioHardwareBadPropertySizeError;
            }
            CFStringRef uid = *(const CFStringRef *)inQualifierData;
            if (uid == NULL || CFGetTypeID(uid) != CFStringGetTypeID()) {
                return kAudioHardwareIllegalOperationError;
            }
            os_unfair_lock_lock(&driver->stateLock);
            bool visible = driver->deviceVisible;
            os_unfair_lock_unlock(&driver->stateLock);
            if (visible && CFEqual(uid, CFSTR(kGlassActAudioDeviceUID))) {
                *(AudioObjectID *)outData = kGlassActAudioObjectID_Device;
            } else {
                *(AudioObjectID *)outData = kAudioObjectUnknown;
            }
            *outDataSize = sizeof(AudioObjectID);
            return kAudioHardwareNoError;
        }

        case kAudioObjectPropertyCustomPropertyInfoList: {
            UInt32 maxItems = inDataSize / (UInt32)sizeof(AudioServerPlugInCustomPropertyInfo);
            UInt32 toCopy = maxItems >= 1 ? 1 : 0;
            if (toCopy == 1) {
                AudioServerPlugInCustomPropertyInfo info;
                info.mSelector = kGlassActAudioPropertyConfig;
                info.mPropertyDataType = kAudioServerPlugInCustomPropertyDataTypeCFPropertyList;
                info.mQualifierDataType = kAudioServerPlugInCustomPropertyDataTypeNone;
                *(AudioServerPlugInCustomPropertyInfo *)outData = info;
            }
            *outDataSize = toCopy * (UInt32)sizeof(AudioServerPlugInCustomPropertyInfo);
            return kAudioHardwareNoError;
        }

        case kGlassActAudioPropertyConfig: {
            if (inDataSize < sizeof(CFPropertyListRef)) return kAudioHardwareBadPropertySizeError;
            os_unfair_lock_lock(&driver->stateLock);
            bool visible = driver->deviceVisible;
            uint32_t channels = driver->activeChannels;
            bool ioRunning = driver->ioClientCount > 0;
            os_unfair_lock_unlock(&driver->stateLock);

            CFDictionaryRef dict = CopyConfigDictionary(visible, channels, ioRunning);
            if (dict == NULL) {
                return kAudioHardwareUnspecifiedError;
            }
            *(CFPropertyListRef *)outData = dict;
            *outDataSize = sizeof(CFPropertyListRef);
            return kAudioHardwareNoError;
        }

        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

static OSStatus PlugIn_SetPropertyData(GlassActAudioDriver *driver,
                                       const AudioObjectPropertyAddress *inAddress,
                                       UInt32 inDataSize,
                                       const void *inData) {
    if (!PlugIn_HasProperty(inAddress)) {
        return kAudioHardwareUnknownPropertyError;
    }
    if (inAddress->mSelector != kGlassActAudioPropertyConfig) {
        return kAudioHardwareUnsupportedOperationError;
    }
    if (inDataSize != sizeof(CFPropertyListRef) || inData == NULL) {
        return kAudioHardwareBadPropertySizeError;
    }
    CFPropertyListRef plist = *(const CFPropertyListRef *)inData;
    if (plist == NULL || CFGetTypeID(plist) != CFDictionaryGetTypeID()) {
        return kAudioHardwareIllegalOperationError;
    }
    CFDictionaryRef dict = (CFDictionaryRef)plist;

    bool hasActive = false;
    bool requestedActive = false;
    CFTypeRef activeVal = CFDictionaryGetValue(dict, CFSTR(kGlassActAudioConfigKeyActive));
    if (activeVal != NULL) {
        if (CFGetTypeID(activeVal) != CFBooleanGetTypeID()) {
            return kAudioHardwareIllegalOperationError;
        }
        hasActive = true;
        requestedActive = CFBooleanGetValue((CFBooleanRef)activeVal);
    }

    bool hasChannels = false;
    int32_t requestedChannels = 0;
    CFTypeRef channelsVal = CFDictionaryGetValue(dict, CFSTR(kGlassActAudioConfigKeyChannels));
    if (channelsVal != NULL) {
        if (CFGetTypeID(channelsVal) != CFNumberGetTypeID()
            || !CFNumberGetValue((CFNumberRef)channelsVal, kCFNumberSInt32Type, &requestedChannels)
            || !IsValidChannelCount(requestedChannels)) {
            return kAudioHardwareIllegalOperationError;
        }
        hasChannels = true;
    }

    if (!hasActive && !hasChannels) {
        return kAudioHardwareIllegalOperationError;
    }

    bool notifyPlugInList = false;
    bool notifyConfigOnly = false;
    bool requestDeviceReconfig = false;
    uint32_t reconfigChannels = 2;

    os_unfair_lock_lock(&driver->stateLock);
    bool wasVisible = driver->deviceVisible;
    bool newVisible = hasActive ? requestedActive : wasVisible;
    uint32_t targetChannels = hasChannels ? (uint32_t)requestedChannels : driver->activeChannels;

    if (!wasVisible && !newVisible) {
        if (driver->activeChannels != targetChannels) {
            driver->activeChannels = targetChannels;
            driver->pendingChannels = targetChannels;
            notifyConfigOnly = true;
        }
    } else if (!wasVisible && newVisible) {
        /* Publish with the requested channel layout immediately before any client opens IO. */
        driver->activeChannels = targetChannels;
        driver->pendingChannels = targetChannels;
        driver->deviceVisible = true;
        notifyPlugInList = true;
    } else if (wasVisible && !newVisible) {
        driver->deviceVisible = false;
        driver->activeChannels = targetChannels;
        driver->pendingChannels = targetChannels;
        notifyPlugInList = true;
    } else {
        /* Already visible: structural channel changes MUST go through RequestDeviceConfigurationChange. */
        if (targetChannels != driver->activeChannels || targetChannels != driver->pendingChannels) {
            driver->pendingChannels = targetChannels;
            requestDeviceReconfig = true;
            reconfigChannels = targetChannels;
        }
    }
    os_unfair_lock_unlock(&driver->stateLock);

    if (notifyPlugInList) {
        AudioObjectPropertyAddress changed[3] = {
            {
                .mSelector = kAudioObjectPropertyOwnedObjects,
                .mScope = kAudioObjectPropertyScopeGlobal,
                .mElement = kAudioObjectPropertyElementMain,
            },
            {
                .mSelector = kAudioPlugInPropertyDeviceList,
                .mScope = kAudioObjectPropertyScopeGlobal,
                .mElement = kAudioObjectPropertyElementMain,
            },
            {
                .mSelector = kGlassActAudioPropertyConfig,
                .mScope = kAudioObjectPropertyScopeGlobal,
                .mElement = kAudioObjectPropertyElementMain,
            },
        };
        DispatchPropertiesChanged(driver, kGlassActAudioObjectID_PlugIn, 3, changed);
    } else if (requestDeviceReconfig) {
        DispatchRequestConfigChange(driver, kGlassActConfigAction_SetChannels, reconfigChannels);
    } else if (notifyConfigOnly) {
        AudioObjectPropertyAddress changed[1] = {
            {
                .mSelector = kGlassActAudioPropertyConfig,
                .mScope = kAudioObjectPropertyScopeGlobal,
                .mElement = kAudioObjectPropertyElementMain,
            }
        };
        DispatchPropertiesChanged(driver, kGlassActAudioObjectID_PlugIn, 1, changed);
    }

    return kAudioHardwareNoError;
}

/* MARK: - Device Property Operations (Output-Only) */

static Boolean Device_HasProperty(const AudioObjectPropertyAddress *inAddress) {
    if (inAddress->mElement != kAudioObjectPropertyElementMain) {
        return false;
    }
    switch (inAddress->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
        case kAudioObjectPropertyOwner:
        case kAudioObjectPropertyName:
        case kAudioObjectPropertyManufacturer:
        case kAudioDevicePropertyDeviceUID:
        case kAudioDevicePropertyModelUID:
        case kAudioDevicePropertyTransportType:
        case kAudioDevicePropertyRelatedDevices:
        case kAudioDevicePropertyClockDomain:
        case kAudioDevicePropertyDeviceIsAlive:
        case kAudioDevicePropertyDeviceIsRunning:
        case kAudioDevicePropertyNominalSampleRate:
        case kAudioDevicePropertyAvailableNominalSampleRates:
        case kAudioDevicePropertyIsHidden:
        case kAudioDevicePropertyZeroTimeStampPeriod:
        case kAudioDevicePropertyClockAlgorithm:
        case kAudioDevicePropertyClockIsStable:
        case kAudioDevicePropertyWantsControlsRestored:
        case kAudioDevicePropertyWantsStreamFormatsRestored:
            return inAddress->mScope == kAudioObjectPropertyScopeGlobal;

        case kAudioObjectPropertyOwnedObjects:
        case kAudioObjectPropertyControlList:
        case kAudioDevicePropertyStreams:
        case kAudioDevicePropertyDeviceCanBeDefaultDevice:
        case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
        case kAudioDevicePropertyLatency:
        case kAudioDevicePropertySafetyOffset:
            return inAddress->mScope == kAudioObjectPropertyScopeGlobal
                || inAddress->mScope == kAudioObjectPropertyScopeInput
                || inAddress->mScope == kAudioObjectPropertyScopeOutput;

        case kAudioDevicePropertyPreferredChannelsForStereo:
        case kAudioDevicePropertyPreferredChannelLayout:
            /* Strictly output-only: input scope has zero channels/streams. */
            return inAddress->mScope == kAudioObjectPropertyScopeOutput;

        default:
            return false;
    }
}

static OSStatus Device_IsPropertySettable(const AudioObjectPropertyAddress *inAddress,
                                          Boolean *outIsSettable) {
    if (!Device_HasProperty(inAddress)) {
        return kAudioHardwareUnknownPropertyError;
    }
    *outIsSettable = false;
    return kAudioHardwareNoError;
}

static OSStatus Device_GetPropertyDataSize(GlassActAudioDriver *driver,
                                           const AudioObjectPropertyAddress *inAddress,
                                           UInt32 *outDataSize) {
    if (!Device_HasProperty(inAddress)) {
        return kAudioHardwareUnknownPropertyError;
    }
    switch (inAddress->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
            *outDataSize = sizeof(AudioClassID);
            return kAudioHardwareNoError;

        case kAudioObjectPropertyOwner:
        case kAudioDevicePropertyRelatedDevices:
            *outDataSize = sizeof(AudioObjectID);
            return kAudioHardwareNoError;

        case kAudioObjectPropertyName:
        case kAudioObjectPropertyManufacturer:
        case kAudioDevicePropertyDeviceUID:
        case kAudioDevicePropertyModelUID:
            *outDataSize = sizeof(CFStringRef);
            return kAudioHardwareNoError;

        case kAudioDevicePropertyTransportType:
        case kAudioDevicePropertyClockDomain:
        case kAudioDevicePropertyDeviceIsAlive:
        case kAudioDevicePropertyDeviceIsRunning:
        case kAudioDevicePropertyDeviceCanBeDefaultDevice:
        case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
        case kAudioDevicePropertyLatency:
        case kAudioDevicePropertySafetyOffset:
        case kAudioDevicePropertyIsHidden:
        case kAudioDevicePropertyZeroTimeStampPeriod:
        case kAudioDevicePropertyClockAlgorithm:
        case kAudioDevicePropertyClockIsStable:
        case kAudioDevicePropertyWantsControlsRestored:
        case kAudioDevicePropertyWantsStreamFormatsRestored:
            *outDataSize = sizeof(UInt32);
            return kAudioHardwareNoError;

        case kAudioDevicePropertyNominalSampleRate:
            *outDataSize = sizeof(Float64);
            return kAudioHardwareNoError;

        case kAudioDevicePropertyAvailableNominalSampleRates:
            *outDataSize = sizeof(AudioValueRange);
            return kAudioHardwareNoError;

        case kAudioObjectPropertyControlList:
            *outDataSize = 0;
            return kAudioHardwareNoError;

        case kAudioObjectPropertyOwnedObjects:
        case kAudioDevicePropertyStreams:
            if (inAddress->mScope == kAudioObjectPropertyScopeInput) {
                /* Output-only: ZERO input streams. */
                *outDataSize = 0;
            } else {
                *outDataSize = sizeof(AudioObjectID);
            }
            return kAudioHardwareNoError;

        case kAudioDevicePropertyPreferredChannelsForStereo:
            *outDataSize = 2 * sizeof(UInt32);
            return kAudioHardwareNoError;

        case kAudioDevicePropertyPreferredChannelLayout: {
            os_unfair_lock_lock(&driver->stateLock);
            uint32_t channels = driver->activeChannels;
            os_unfair_lock_unlock(&driver->stateLock);
            *outDataSize = PreferredChannelLayoutByteSize(channels);
            return kAudioHardwareNoError;
        }

        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

static OSStatus Device_GetPropertyData(GlassActAudioDriver *driver,
                                       const AudioObjectPropertyAddress *inAddress,
                                       UInt32 inDataSize,
                                       UInt32 *outDataSize,
                                       void *outData) {
    if (!Device_HasProperty(inAddress)) {
        return kAudioHardwareUnknownPropertyError;
    }
    switch (inAddress->mSelector) {
        case kAudioObjectPropertyBaseClass:
            if (inDataSize < sizeof(AudioClassID)) return kAudioHardwareBadPropertySizeError;
            *(AudioClassID *)outData = kAudioObjectClassID;
            *outDataSize = sizeof(AudioClassID);
            return kAudioHardwareNoError;

        case kAudioObjectPropertyClass:
            if (inDataSize < sizeof(AudioClassID)) return kAudioHardwareBadPropertySizeError;
            *(AudioClassID *)outData = kAudioDeviceClassID;
            *outDataSize = sizeof(AudioClassID);
            return kAudioHardwareNoError;

        case kAudioObjectPropertyOwner:
            if (inDataSize < sizeof(AudioObjectID)) return kAudioHardwareBadPropertySizeError;
            *(AudioObjectID *)outData = kGlassActAudioObjectID_PlugIn;
            *outDataSize = sizeof(AudioObjectID);
            return kAudioHardwareNoError;

        case kAudioObjectPropertyName:
            if (inDataSize < sizeof(CFStringRef)) return kAudioHardwareBadPropertySizeError;
            *(CFStringRef *)outData = (CFStringRef)CFRetain(CFSTR(kGlassActAudioDeviceName));
            *outDataSize = sizeof(CFStringRef);
            return kAudioHardwareNoError;

        case kAudioObjectPropertyManufacturer:
            if (inDataSize < sizeof(CFStringRef)) return kAudioHardwareBadPropertySizeError;
            *(CFStringRef *)outData = (CFStringRef)CFRetain(CFSTR(kGlassActAudioManufacturer));
            *outDataSize = sizeof(CFStringRef);
            return kAudioHardwareNoError;

        case kAudioDevicePropertyDeviceUID:
            if (inDataSize < sizeof(CFStringRef)) return kAudioHardwareBadPropertySizeError;
            *(CFStringRef *)outData = (CFStringRef)CFRetain(CFSTR(kGlassActAudioDeviceUID));
            *outDataSize = sizeof(CFStringRef);
            return kAudioHardwareNoError;

        case kAudioDevicePropertyModelUID:
            if (inDataSize < sizeof(CFStringRef)) return kAudioHardwareBadPropertySizeError;
            *(CFStringRef *)outData = (CFStringRef)CFRetain(CFSTR(kGlassActAudioDeviceModelUID));
            *outDataSize = sizeof(CFStringRef);
            return kAudioHardwareNoError;

        case kAudioDevicePropertyTransportType:
            if (inDataSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32 *)outData = kAudioDeviceTransportTypeVirtual;
            *outDataSize = sizeof(UInt32);
            return kAudioHardwareNoError;

        case kAudioDevicePropertyRelatedDevices: {
            UInt32 maxItems = inDataSize / (UInt32)sizeof(AudioObjectID);
            UInt32 toCopy = maxItems >= 1 ? 1 : 0;
            if (toCopy == 1) {
                *(AudioObjectID *)outData = kGlassActAudioObjectID_Device;
            }
            *outDataSize = toCopy * (UInt32)sizeof(AudioObjectID);
            return kAudioHardwareNoError;
        }

        case kAudioDevicePropertyClockDomain:
        case kAudioDevicePropertyLatency:
        case kAudioDevicePropertySafetyOffset:
        case kAudioDevicePropertyIsHidden:
        case kAudioDevicePropertyWantsControlsRestored:
        case kAudioDevicePropertyWantsStreamFormatsRestored:
            if (inDataSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32 *)outData = 0;
            *outDataSize = sizeof(UInt32);
            return kAudioHardwareNoError;

        case kAudioDevicePropertyDeviceIsAlive:
        case kAudioDevicePropertyClockIsStable:
            if (inDataSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32 *)outData = 1;
            *outDataSize = sizeof(UInt32);
            return kAudioHardwareNoError;

        case kAudioDevicePropertyDeviceIsRunning: {
            if (inDataSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            os_unfair_lock_lock(&driver->stateLock);
            UInt32 running = driver->ioClientCount > 0 ? 1 : 0;
            os_unfair_lock_unlock(&driver->stateLock);
            *(UInt32 *)outData = running;
            *outDataSize = sizeof(UInt32);
            return kAudioHardwareNoError;
        }

        case kAudioDevicePropertyDeviceCanBeDefaultDevice:
        case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
            if (inDataSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32 *)outData = (inAddress->mScope == kAudioObjectPropertyScopeInput) ? 0 : 1;
            *outDataSize = sizeof(UInt32);
            return kAudioHardwareNoError;

        case kAudioDevicePropertyZeroTimeStampPeriod:
            if (inDataSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32 *)outData = (UInt32)kGlassActAudioZeroTimeStampPeriod;
            *outDataSize = sizeof(UInt32);
            return kAudioHardwareNoError;

        case kAudioDevicePropertyClockAlgorithm:
            if (inDataSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32 *)outData = kAudioDeviceClockAlgorithmRaw;
            *outDataSize = sizeof(UInt32);
            return kAudioHardwareNoError;

        case kAudioDevicePropertyNominalSampleRate:
            if (inDataSize < sizeof(Float64)) return kAudioHardwareBadPropertySizeError;
            *(Float64 *)outData = (Float64)kGlassActAudioSampleRate;
            *outDataSize = sizeof(Float64);
            return kAudioHardwareNoError;

        case kAudioDevicePropertyAvailableNominalSampleRates: {
            UInt32 maxItems = inDataSize / (UInt32)sizeof(AudioValueRange);
            UInt32 toCopy = maxItems >= 1 ? 1 : 0;
            if (toCopy == 1) {
                AudioValueRange range = {
                    .mMinimum = (Float64)kGlassActAudioSampleRate,
                    .mMaximum = (Float64)kGlassActAudioSampleRate,
                };
                *(AudioValueRange *)outData = range;
            }
            *outDataSize = toCopy * (UInt32)sizeof(AudioValueRange);
            return kAudioHardwareNoError;
        }

        case kAudioObjectPropertyControlList:
            *outDataSize = 0;
            return kAudioHardwareNoError;

        case kAudioObjectPropertyOwnedObjects:
        case kAudioDevicePropertyStreams: {
            if (inAddress->mScope == kAudioObjectPropertyScopeInput) {
                *outDataSize = 0;
                return kAudioHardwareNoError;
            }
            UInt32 maxItems = inDataSize / (UInt32)sizeof(AudioObjectID);
            UInt32 toCopy = maxItems >= 1 ? 1 : 0;
            if (toCopy == 1) {
                *(AudioObjectID *)outData = kGlassActAudioObjectID_StreamOutput;
            }
            *outDataSize = toCopy * (UInt32)sizeof(AudioObjectID);
            return kAudioHardwareNoError;
        }

        case kAudioDevicePropertyPreferredChannelsForStereo: {
            if (inDataSize < 2 * sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            UInt32 *pair = (UInt32 *)outData;
            pair[0] = 1;
            pair[1] = 2;
            *outDataSize = 2 * sizeof(UInt32);
            return kAudioHardwareNoError;
        }

        case kAudioDevicePropertyPreferredChannelLayout: {
            os_unfair_lock_lock(&driver->stateLock);
            uint32_t channels = driver->activeChannels;
            os_unfair_lock_unlock(&driver->stateLock);
            UInt32 needed = PreferredChannelLayoutByteSize(channels);
            if (inDataSize < needed) return kAudioHardwareBadPropertySizeError;
            FillPreferredChannelLayout(outData, channels);
            *outDataSize = needed;
            return kAudioHardwareNoError;
        }

        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

/* MARK: - Output Stream Property Operations */

static Boolean Stream_HasProperty(const AudioObjectPropertyAddress *inAddress) {
    if (inAddress->mElement != kAudioObjectPropertyElementMain) {
        return false;
    }
    if (inAddress->mScope != kAudioObjectPropertyScopeGlobal
        && inAddress->mScope != kAudioObjectPropertyScopeOutput) {
        return false;
    }
    switch (inAddress->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
        case kAudioObjectPropertyOwner:
        case kAudioObjectPropertyOwnedObjects:
        case kAudioStreamPropertyIsActive:
        case kAudioStreamPropertyDirection:
        case kAudioStreamPropertyTerminalType:
        case kAudioStreamPropertyStartingChannel:
        case kAudioStreamPropertyLatency:
        case kAudioStreamPropertyVirtualFormat:
        case kAudioStreamPropertyPhysicalFormat:
        case kAudioStreamPropertyAvailableVirtualFormats:
        case kAudioStreamPropertyAvailablePhysicalFormats:
            return true;
        default:
            return false;
    }
}

static OSStatus Stream_IsPropertySettable(const AudioObjectPropertyAddress *inAddress,
                                          Boolean *outIsSettable) {
    if (!Stream_HasProperty(inAddress)) {
        return kAudioHardwareUnknownPropertyError;
    }
    *outIsSettable = false;
    return kAudioHardwareNoError;
}

static OSStatus Stream_GetPropertyDataSize(const AudioObjectPropertyAddress *inAddress,
                                           UInt32 *outDataSize) {
    if (!Stream_HasProperty(inAddress)) {
        return kAudioHardwareUnknownPropertyError;
    }
    switch (inAddress->mSelector) {
        case kAudioObjectPropertyBaseClass:
        case kAudioObjectPropertyClass:
            *outDataSize = sizeof(AudioClassID);
            return kAudioHardwareNoError;
        case kAudioObjectPropertyOwner:
            *outDataSize = sizeof(AudioObjectID);
            return kAudioHardwareNoError;
        case kAudioObjectPropertyOwnedObjects:
            *outDataSize = 0;
            return kAudioHardwareNoError;
        case kAudioStreamPropertyIsActive:
        case kAudioStreamPropertyDirection:
        case kAudioStreamPropertyTerminalType:
        case kAudioStreamPropertyStartingChannel:
        case kAudioStreamPropertyLatency:
            *outDataSize = sizeof(UInt32);
            return kAudioHardwareNoError;
        case kAudioStreamPropertyVirtualFormat:
        case kAudioStreamPropertyPhysicalFormat:
            *outDataSize = sizeof(AudioStreamBasicDescription);
            return kAudioHardwareNoError;
        case kAudioStreamPropertyAvailableVirtualFormats:
        case kAudioStreamPropertyAvailablePhysicalFormats:
            *outDataSize = sizeof(AudioStreamRangedDescription);
            return kAudioHardwareNoError;
        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

static OSStatus Stream_GetPropertyData(GlassActAudioDriver *driver,
                                       const AudioObjectPropertyAddress *inAddress,
                                       UInt32 inDataSize,
                                       UInt32 *outDataSize,
                                       void *outData) {
    if (!Stream_HasProperty(inAddress)) {
        return kAudioHardwareUnknownPropertyError;
    }
    switch (inAddress->mSelector) {
        case kAudioObjectPropertyBaseClass:
            if (inDataSize < sizeof(AudioClassID)) return kAudioHardwareBadPropertySizeError;
            *(AudioClassID *)outData = kAudioObjectClassID;
            *outDataSize = sizeof(AudioClassID);
            return kAudioHardwareNoError;

        case kAudioObjectPropertyClass:
            if (inDataSize < sizeof(AudioClassID)) return kAudioHardwareBadPropertySizeError;
            *(AudioClassID *)outData = kAudioStreamClassID;
            *outDataSize = sizeof(AudioClassID);
            return kAudioHardwareNoError;

        case kAudioObjectPropertyOwner:
            if (inDataSize < sizeof(AudioObjectID)) return kAudioHardwareBadPropertySizeError;
            *(AudioObjectID *)outData = kGlassActAudioObjectID_Device;
            *outDataSize = sizeof(AudioObjectID);
            return kAudioHardwareNoError;

        case kAudioObjectPropertyOwnedObjects:
            *outDataSize = 0;
            return kAudioHardwareNoError;

        case kAudioStreamPropertyIsActive:
        case kAudioStreamPropertyStartingChannel:
            if (inDataSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32 *)outData = 1;
            *outDataSize = sizeof(UInt32);
            return kAudioHardwareNoError;

        case kAudioStreamPropertyDirection:
        case kAudioStreamPropertyLatency:
            if (inDataSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            /* Direction 0 = Output stream. */
            *(UInt32 *)outData = 0;
            *outDataSize = sizeof(UInt32);
            return kAudioHardwareNoError;

        case kAudioStreamPropertyTerminalType:
            if (inDataSize < sizeof(UInt32)) return kAudioHardwareBadPropertySizeError;
            *(UInt32 *)outData = kAudioStreamTerminalTypeSpeaker;
            *outDataSize = sizeof(UInt32);
            return kAudioHardwareNoError;

        case kAudioStreamPropertyVirtualFormat:
        case kAudioStreamPropertyPhysicalFormat: {
            if (inDataSize < sizeof(AudioStreamBasicDescription)) {
                return kAudioHardwareBadPropertySizeError;
            }
            os_unfair_lock_lock(&driver->stateLock);
            uint32_t channels = driver->activeChannels;
            os_unfair_lock_unlock(&driver->stateLock);
            FillStreamFormat((AudioStreamBasicDescription *)outData, channels);
            *outDataSize = sizeof(AudioStreamBasicDescription);
            return kAudioHardwareNoError;
        }

        case kAudioStreamPropertyAvailableVirtualFormats:
        case kAudioStreamPropertyAvailablePhysicalFormats: {
            UInt32 maxItems = inDataSize / (UInt32)sizeof(AudioStreamRangedDescription);
            UInt32 toCopy = maxItems >= 1 ? 1 : 0;
            if (toCopy == 1) {
                os_unfair_lock_lock(&driver->stateLock);
                uint32_t channels = driver->activeChannels;
                os_unfair_lock_unlock(&driver->stateLock);
                AudioStreamRangedDescription ranged;
                FillStreamFormat(&ranged.mFormat, channels);
                ranged.mSampleRateRange.mMinimum = (Float64)kGlassActAudioSampleRate;
                ranged.mSampleRateRange.mMaximum = (Float64)kGlassActAudioSampleRate;
                *(AudioStreamRangedDescription *)outData = ranged;
            }
            *outDataSize = toCopy * (UInt32)sizeof(AudioStreamRangedDescription);
            return kAudioHardwareNoError;
        }

        default:
            return kAudioHardwareUnknownPropertyError;
    }
}

/* MARK: - Property Dispatch */

static Boolean GlassActAudio_HasProperty(AudioServerPlugInDriverRef inDriver,
                                         AudioObjectID inObjectID,
                                         pid_t inClientProcessID,
                                         const AudioObjectPropertyAddress *inAddress) {
    (void)inClientProcessID;
    if (inDriver == NULL || inAddress == NULL) {
        return false;
    }
    switch (inObjectID) {
        case kGlassActAudioObjectID_PlugIn:
            return PlugIn_HasProperty(inAddress);
        case kGlassActAudioObjectID_Device:
            return Device_HasProperty(inAddress);
        case kGlassActAudioObjectID_StreamOutput:
            return Stream_HasProperty(inAddress);
        default:
            return false;
    }
}

static OSStatus GlassActAudio_IsPropertySettable(AudioServerPlugInDriverRef inDriver,
                                                 AudioObjectID inObjectID,
                                                 pid_t inClientProcessID,
                                                 const AudioObjectPropertyAddress *inAddress,
                                                 Boolean *outIsSettable) {
    (void)inClientProcessID;
    if (inDriver == NULL || inAddress == NULL || outIsSettable == NULL) {
        return kAudioHardwareIllegalOperationError;
    }
    switch (inObjectID) {
        case kGlassActAudioObjectID_PlugIn:
            return PlugIn_IsPropertySettable(inAddress, outIsSettable);
        case kGlassActAudioObjectID_Device:
            return Device_IsPropertySettable(inAddress, outIsSettable);
        case kGlassActAudioObjectID_StreamOutput:
            return Stream_IsPropertySettable(inAddress, outIsSettable);
        default:
            return kAudioHardwareBadObjectError;
    }
}

static OSStatus GlassActAudio_GetPropertyDataSize(AudioServerPlugInDriverRef inDriver,
                                                  AudioObjectID inObjectID,
                                                  pid_t inClientProcessID,
                                                  const AudioObjectPropertyAddress *inAddress,
                                                  UInt32 inQualifierDataSize,
                                                  const void *inQualifierData,
                                                  UInt32 *outDataSize) {
    GlassActAudioDriver *driver = DriverFromRef(inDriver);
    (void)inClientProcessID;
    (void)inQualifierDataSize;
    (void)inQualifierData;
    if (driver == NULL || inAddress == NULL || outDataSize == NULL) {
        return kAudioHardwareIllegalOperationError;
    }
    switch (inObjectID) {
        case kGlassActAudioObjectID_PlugIn:
            return PlugIn_GetPropertyDataSize(driver, inAddress, outDataSize);
        case kGlassActAudioObjectID_Device:
            return Device_GetPropertyDataSize(driver, inAddress, outDataSize);
        case kGlassActAudioObjectID_StreamOutput:
            return Stream_GetPropertyDataSize(inAddress, outDataSize);
        default:
            return kAudioHardwareBadObjectError;
    }
}

static OSStatus GlassActAudio_GetPropertyData(AudioServerPlugInDriverRef inDriver,
                                              AudioObjectID inObjectID,
                                              pid_t inClientProcessID,
                                              const AudioObjectPropertyAddress *inAddress,
                                              UInt32 inQualifierDataSize,
                                              const void *inQualifierData,
                                              UInt32 inDataSize,
                                              UInt32 *outDataSize,
                                              void *outData) {
    GlassActAudioDriver *driver = DriverFromRef(inDriver);
    (void)inClientProcessID;
    if (driver == NULL || inAddress == NULL || outDataSize == NULL
        || (inDataSize > 0 && outData == NULL)) {
        return kAudioHardwareIllegalOperationError;
    }
    switch (inObjectID) {
        case kGlassActAudioObjectID_PlugIn:
            return PlugIn_GetPropertyData(driver, inAddress, inQualifierDataSize, inQualifierData,
                                          inDataSize, outDataSize, outData);
        case kGlassActAudioObjectID_Device:
            return Device_GetPropertyData(driver, inAddress, inDataSize, outDataSize, outData);
        case kGlassActAudioObjectID_StreamOutput:
            return Stream_GetPropertyData(driver, inAddress, inDataSize, outDataSize, outData);
        default:
            return kAudioHardwareBadObjectError;
    }
}

static OSStatus GlassActAudio_SetPropertyData(AudioServerPlugInDriverRef inDriver,
                                              AudioObjectID inObjectID,
                                              pid_t inClientProcessID,
                                              const AudioObjectPropertyAddress *inAddress,
                                              UInt32 inQualifierDataSize,
                                              const void *inQualifierData,
                                              UInt32 inDataSize,
                                              const void *inData) {
    GlassActAudioDriver *driver = DriverFromRef(inDriver);
    (void)inClientProcessID;
    (void)inQualifierDataSize;
    (void)inQualifierData;
    if (driver == NULL || inAddress == NULL) {
        return kAudioHardwareIllegalOperationError;
    }
    switch (inObjectID) {
        case kGlassActAudioObjectID_PlugIn:
            return PlugIn_SetPropertyData(driver, inAddress, inDataSize, inData);
        case kGlassActAudioObjectID_Device:
            return Device_HasProperty(inAddress)
                ? kAudioHardwareUnsupportedOperationError
                : kAudioHardwareUnknownPropertyError;
        case kGlassActAudioObjectID_StreamOutput:
            return Stream_HasProperty(inAddress)
                ? kAudioHardwareUnsupportedOperationError
                : kAudioHardwareUnknownPropertyError;
        default:
            return kAudioHardwareBadObjectError;
    }
}

/* MARK: - IO Operations (Real-Time Safe) */

static OSStatus GlassActAudio_StartIO(AudioServerPlugInDriverRef inDriver,
                                      AudioObjectID inDeviceObjectID,
                                      UInt32 inClientID) {
    GlassActAudioDriver *driver = DriverFromRef(inDriver);
    (void)inClientID;
    if (driver == NULL || inDeviceObjectID != kGlassActAudioObjectID_Device) {
        return kAudioHardwareBadObjectError;
    }
    os_unfair_lock_lock(&driver->stateLock);
    if (driver->ioClientCount == UINT32_MAX) {
        os_unfair_lock_unlock(&driver->stateLock);
        return kAudioHardwareIllegalOperationError;
    }
    bool firstClient = (driver->ioClientCount == 0);
    driver->ioClientCount += 1;
    if (firstClient) {
        atomic_store_explicit(&driver->anchorHostTime, mach_absolute_time(), memory_order_release);
        atomic_fetch_add_explicit(&driver->clockSeed, 1, memory_order_acq_rel);
    }
    os_unfair_lock_unlock(&driver->stateLock);
    return kAudioHardwareNoError;
}

static OSStatus GlassActAudio_StopIO(AudioServerPlugInDriverRef inDriver,
                                     AudioObjectID inDeviceObjectID,
                                     UInt32 inClientID) {
    GlassActAudioDriver *driver = DriverFromRef(inDriver);
    (void)inClientID;
    if (driver == NULL || inDeviceObjectID != kGlassActAudioObjectID_Device) {
        return kAudioHardwareBadObjectError;
    }
    os_unfair_lock_lock(&driver->stateLock);
    if (driver->ioClientCount > 0) {
        driver->ioClientCount -= 1;
    }
    os_unfair_lock_unlock(&driver->stateLock);
    return kAudioHardwareNoError;
}

static OSStatus GlassActAudio_GetZeroTimeStamp(AudioServerPlugInDriverRef inDriver,
                                               AudioObjectID inDeviceObjectID,
                                               UInt32 inClientID,
                                               Float64 *outSampleTime,
                                               UInt64 *outHostTime,
                                               UInt64 *outSeed) {
    GlassActAudioDriver *driver = DriverFromRef(inDriver);
    (void)inClientID;
    if (driver == NULL || inDeviceObjectID != kGlassActAudioObjectID_Device
        || outSampleTime == NULL || outHostTime == NULL || outSeed == NULL) {
        return kAudioHardwareBadObjectError;
    }

    uint64_t now = mach_absolute_time();
    uint64_t anchor = atomic_load_explicit(&driver->anchorHostTime, memory_order_acquire);
    uint64_t seed = atomic_load_explicit(&driver->clockSeed, memory_order_acquire);

    Float64 ticksPerRing = driver->hostTicksPerFrame * (Float64)kGlassActAudioZeroTimeStampPeriod;
    uint64_t cycles = 0;
    if (now >= anchor && ticksPerRing > 0.0) {
        cycles = (uint64_t)((Float64)(now - anchor) / ticksPerRing);
    }

    *outSampleTime = (Float64)(cycles * (uint64_t)kGlassActAudioZeroTimeStampPeriod);
    *outHostTime = anchor + (uint64_t)((Float64)cycles * ticksPerRing);
    *outSeed = seed;
    return kAudioHardwareNoError;
}

static OSStatus GlassActAudio_WillDoIOOperation(AudioServerPlugInDriverRef inDriver,
                                                AudioObjectID inDeviceObjectID,
                                                UInt32 inClientID,
                                                UInt32 inOperationID,
                                                Boolean *outWillDo,
                                                Boolean *outWillDoInPlace) {
    (void)inDriver;
    (void)inClientID;
    if (inDeviceObjectID != kGlassActAudioObjectID_Device
        || outWillDo == NULL || outWillDoInPlace == NULL) {
        return kAudioHardwareBadObjectError;
    }
    if (inOperationID == kAudioServerPlugInIOOperationWriteMix) {
        *outWillDo = true;
        *outWillDoInPlace = true;
    } else {
        *outWillDo = false;
        *outWillDoInPlace = true;
    }
    return kAudioHardwareNoError;
}

static OSStatus GlassActAudio_BeginIOOperation(AudioServerPlugInDriverRef inDriver,
                                               AudioObjectID inDeviceObjectID,
                                               UInt32 inClientID,
                                               UInt32 inOperationID,
                                               UInt32 inIOBufferFrameSize,
                                               const AudioServerPlugInIOCycleInfo *inIOCycleInfo) {
    (void)inDriver;
    (void)inDeviceObjectID;
    (void)inClientID;
    (void)inOperationID;
    (void)inIOBufferFrameSize;
    (void)inIOCycleInfo;
    return kAudioHardwareNoError;
}

static OSStatus GlassActAudio_DoIOOperation(AudioServerPlugInDriverRef inDriver,
                                            AudioObjectID inDeviceObjectID,
                                            AudioObjectID inStreamObjectID,
                                            UInt32 inClientID,
                                            UInt32 inOperationID,
                                            UInt32 inIOBufferFrameSize,
                                            const AudioServerPlugInIOCycleInfo *inIOCycleInfo,
                                            void *ioMainBuffer,
                                            void *ioSecondaryBuffer) {
    (void)inDriver;
    (void)inClientID;
    (void)inIOBufferFrameSize;
    (void)inIOCycleInfo;
    (void)ioMainBuffer;
    (void)ioSecondaryBuffer;
    if (inDeviceObjectID != kGlassActAudioObjectID_Device
        || inStreamObjectID != kGlassActAudioObjectID_StreamOutput) {
        return kAudioHardwareBadObjectError;
    }
    /* Output-only sink: macOS Core Audio Process Tap taps the stream upstream
     * in coreaudiod's mix engine; WriteMix discards rendered frames in O(1). */
    if (inOperationID == kAudioServerPlugInIOOperationWriteMix) {
        return kAudioHardwareNoError;
    }
    return kAudioHardwareUnsupportedOperationError;
}

static OSStatus GlassActAudio_EndIOOperation(AudioServerPlugInDriverRef inDriver,
                                             AudioObjectID inDeviceObjectID,
                                             UInt32 inClientID,
                                             UInt32 inOperationID,
                                             UInt32 inIOBufferFrameSize,
                                             const AudioServerPlugInIOCycleInfo *inIOCycleInfo) {
    (void)inDriver;
    (void)inDeviceObjectID;
    (void)inClientID;
    (void)inOperationID;
    (void)inIOBufferFrameSize;
    (void)inIOCycleInfo;
    return kAudioHardwareNoError;
}

/* MARK: - Interface Table & Factory */

static AudioServerPlugInDriverInterface gGlassActAudioDriverInterface = {
    ._reserved = NULL,
    .QueryInterface = GlassActAudio_QueryInterface,
    .AddRef = GlassActAudio_AddRef,
    .Release = GlassActAudio_Release,
    .Initialize = GlassActAudio_Initialize,
    .CreateDevice = GlassActAudio_CreateDevice,
    .DestroyDevice = GlassActAudio_DestroyDevice,
    .AddDeviceClient = GlassActAudio_AddDeviceClient,
    .RemoveDeviceClient = GlassActAudio_RemoveDeviceClient,
    .PerformDeviceConfigurationChange = GlassActAudio_PerformDeviceConfigurationChange,
    .AbortDeviceConfigurationChange = GlassActAudio_AbortDeviceConfigurationChange,
    .HasProperty = GlassActAudio_HasProperty,
    .IsPropertySettable = GlassActAudio_IsPropertySettable,
    .GetPropertyDataSize = GlassActAudio_GetPropertyDataSize,
    .GetPropertyData = GlassActAudio_GetPropertyData,
    .SetPropertyData = GlassActAudio_SetPropertyData,
    .StartIO = GlassActAudio_StartIO,
    .StopIO = GlassActAudio_StopIO,
    .GetZeroTimeStamp = GlassActAudio_GetZeroTimeStamp,
    .WillDoIOOperation = GlassActAudio_WillDoIOOperation,
    .BeginIOOperation = GlassActAudio_BeginIOOperation,
    .DoIOOperation = GlassActAudio_DoIOOperation,
    .EndIOOperation = GlassActAudio_EndIOOperation,
};

void *GlassActAudio_Create(CFAllocatorRef inAllocator, CFUUIDRef inRequestedTypeUUID) {
    (void)inAllocator;
    if (inRequestedTypeUUID == NULL || !CFEqual(inRequestedTypeUUID, kAudioServerPlugInTypeUUID)) {
        return NULL;
    }
    GlassActAudioDriver *driver = (GlassActAudioDriver *)calloc(1, sizeof(*driver));
    if (driver == NULL) {
        return NULL;
    }
    driver->interface = &gGlassActAudioDriverInterface;
    atomic_init(&driver->refCount, 1);
    driver->stateLock = OS_UNFAIR_LOCK_INIT;
    driver->notifyQueue = dispatch_queue_create("app.glassact.audio-driver.notify", DISPATCH_QUEUE_SERIAL);
    if (driver->notifyQueue == NULL) {
        free(driver);
        return NULL;
    }
    driver->activeChannels = 2;
    driver->pendingChannels = 2;
    driver->hostTicksPerFrame = 500.0;
    atomic_init(&driver->anchorHostTime, 0);
    atomic_init(&driver->clockSeed, 1);
    return driver;
}

#endif /* defined(__APPLE__) && TARGET_OS_OSX */
