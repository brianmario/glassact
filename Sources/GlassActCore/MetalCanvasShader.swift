/// §5. Textures and the sRGB-tagged layer hold *encoded* values throughout.
/// Raster coordinates start at the top left. The tile decision applies at
/// each source sample, including across a mixed video/lossless boundary.
enum MetalCanvasShader {
    static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct Parameters {
        float4 coefficients;
        float4 range; // Y bias, Y scale, CbCr bias, CbCr scale
        float2 scale;
        float2 chromaOffset;
        uint columns;
        uint nearest;
        uint2 padding;
    };

    vertex float4 canvasVertex(uint id [[vertex_id]]) {
        return float4(id == 1 ? 3 : -1, id == 2 ? 3 : -1, 0, 1);
    }

    struct Picture {
        texture2d<float> canvas;
        texture2d<float> luma;
        texture2d<float> chroma;
        const device uchar *mask;
        constant Parameters &p;

        bool video(uint2 xy) const {
            return mask[(xy.y >> 6) * p.columns + (xy.x >> 6)] != 0;
        }

        float3 rgb(float2 pos, bool useVideo) const {
            constexpr sampler linear(coord::pixel, filter::linear, address::clamp_to_edge);
            if (!useVideo) return canvas.sample(linear, pos).rgb;
            float y = (luma.sample(linear, pos).r - p.range.x) * p.range.y;
            float2 uv = (chroma.sample(linear, pos * 0.5f + p.chromaOffset).rg - p.range.z) * p.range.w;
            float4 k = p.coefficients;
            return saturate(y + float3(k.x * uv.y, k.y * uv.y + k.z * uv.x, k.w * uv.x));
        }

        float3 point(uint2 xy) const {
            return rgb(float2(xy) + 0.5f, video(xy));
        }

        float3 tap(float2 pos) const {
            // Hardware filtering within a tile. At an edge, select the
            // source of each neighbour before mixing. Canvas texels under
            // the video may be arbitrarily old, even uninitialized.
            float2 limit = float2(canvas.get_width(), canvas.get_height()) - 1;
            float2 s = clamp(pos - 0.5f, 0.0f, limit);
            uint2 a = uint2(s), b = uint2(min(s + 1, limit));
            if (all((a >> 6) == (b >> 6))) return rgb(pos, video(a));
            float2 f = fract(s);
            return mix(mix(point(a), point(uint2(b.x, a.y)), f.x),
                       mix(point(uint2(a.x, b.y)), point(b), f.x), f.y);
        }
    };

    fragment float4 canvasFragment(float4 screen [[position]],
                                   texture2d<float> canvas [[texture(0)]],
                                   texture2d<float> luma [[texture(1)]],
                                   texture2d<float> chroma [[texture(2)]],
                                   const device uchar *mask [[buffer(0)]],
                                   constant Parameters &p [[buffer(1)]]) {
        Picture image = { canvas, luma, chroma, mask, p };
        float2 pos = screen.xy * p.scale;
        if (p.nearest) return float4(image.point(uint2(pos)), 1);
        if (all(p.scale <= 1.0f)) return float4(image.tap(pos), 1);
        float2 dx = dfdx(pos) * 0.25f, dy = dfdy(pos) * 0.25f;
        return float4(0.25f * (image.tap(pos - dx - dy) + image.tap(pos + dx - dy)
                             + image.tap(pos - dx + dy) + image.tap(pos + dx + dy)), 1);
    }
    """
}
