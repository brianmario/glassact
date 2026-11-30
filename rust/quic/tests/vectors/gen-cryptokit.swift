// Prints AES-128-GCM and HKDF-SHA256 cases from CryptoKit, on SplitMix64 inputs (seed 7), for the
// crate's cross-check (cryptokit.txt). Run: swift rust/quic/tests/vectors/gen-cryptokit.swift > rust/quic/tests/vectors/cryptokit.txt
import CryptoKit
import Foundation

var s: UInt64 = 7
func next() -> UInt64 {
    s &+= 0x9E37_79B9_7F4A_7C15
    var z = s
    z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
    z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
    return z ^ (z >> 31)
}
func bytes(_ n: Int) -> [UInt8] { (0..<n).map { _ in UInt8(truncatingIfNeeded: next()) } }
func hex(_ b: some Sequence<UInt8>) -> String { b.map { String(format: "%02x", $0) }.joined() }

for len in [0, 1, 15, 16, 17, 63, 64, 65, 255, 1150, 1397] {
    for aadLen in [0, 5, 21] {
        let key = bytes(16), nonce = bytes(12), aad = bytes(aadLen), pt = bytes(len)
        let box = try! AES.GCM.seal(pt, using: SymmetricKey(data: key), nonce: AES.GCM.Nonce(data: nonce), authenticating: aad)
        print("gcm \(hex(key)) \(hex(nonce)) \(hex(aad)).\(hex(pt)).\(hex(box.ciphertext)) \(hex(box.tag))")
    }
}
for (ikmLen, saltLen, infoLen, outLen) in [(16, 0, 0, 32), (32, 20, 10, 42), (8, 64, 255, 100), (80, 80, 80, 255)] {
    let ikm = bytes(ikmLen), salt = bytes(saltLen), info = bytes(infoLen)
    let okm = HKDF<SHA256>.deriveKey(inputKeyMaterial: SymmetricKey(data: ikm), salt: salt, info: info, outputByteCount: outLen)
    print("hkdf \(hex(ikm)).\(hex(salt)).\(hex(info)) \(okm.withUnsafeBytes { hex($0) })")
}
