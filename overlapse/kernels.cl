// Everything that runs on the graphics card. Pictures are linear light in blue, green, red order until `finish`.

constant sampler_t NEAREST = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_NEAREST;
constant sampler_t LINEAR = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP | CLK_FILTER_LINEAR;

// ==================================================================== alignment

// Best and second best dot product of every descriptor (128 bytes) with all others
kernel void match_descriptors(global const uchar16 *query, global const uchar16 *train, int train_count,
                              global int *best, global float2 *scores)
{
    int i = get_global_id(0), best_index = -1;
    float first = -1, second = -1;
    float16 own[8];
    for (int k = 0; k < 8; k++) own[k] = convert_float16(query[i * 8 + k]);
    for (int j = 0; j < train_count; j++) {
        float16 sum = 0;
        for (int k = 0; k < 8; k++) sum += own[k] * convert_float16(train[j * 8 + k]);
        float8 eight = sum.lo + sum.hi;
        float4 four = eight.lo + eight.hi;
        float2 two = four.lo + four.hi;
        float score = two.x + two.y;
        if (score > first) {
            second = first;
            first = score;
            best_index = j;
        } else if (score > second) {
            second = score;
        }
    }
    best[i] = best_index;
    scores[i] = (float2)(first, second);
}

// Sums for the weighted correlation of image b with image a moved by many trial homographies.
// a, b: (texture, weight). One work item sums one row of one (trial, small offset); the host adds up the rows.
kernel void correlate_rows(read_only image2d_t a, read_only image2d_t b, global const float *inverse, float step,
                           global float8 *out)
{
    int y = get_global_id(0), offset = get_global_id(1), trial = get_global_id(2);
    int width = get_image_width(b);
    global const float *h = inverse + 9 * trial;
    float dx = (offset % 3 - 1) * step, dy = (offset / 3 - 1) * step;
    float8 sums = 0;
    for (int x = 0; x < width; x++) {
        float px = x - dx, py = y - dy;
        float depth = h[6] * px + h[7] * py + h[8];
        if (depth <= 0) continue;
        float2 position = (float2)(h[0] * px + h[1] * py + h[2], h[3] * px + h[4] * py + h[5]) / depth;
        float2 u = read_imagef(a, LINEAR, position + 0.5f).xy;
        float2 v = read_imagef(b, NEAREST, (int2)(x, y)).xy;
        float weight = u.y * v.y;
        sums += weight * (float8)(1, u.x, v.x, u.x * u.x, v.x * v.x, u.x * v.x, 0, 0);
    }
    out[(trial * 9 + offset) * get_global_size(0) + y] = sums;
}

// ==================================================================== helpers

static inline float to_linear(float v)
{
    return v < 0.04045f ? v / 12.92f : pow((v + 0.055f) / 1.055f, 2.4f);
}

static inline float4 to_srgb(float4 v)
{
    v = clamp(v, 0.f, 1.f);
    return select(1.055f * pow(v, 1 / 2.4f) - 0.055f, 12.92f * v, v < 0.0031308f);
}

// Bilinear lookup in a buffer: pixel centres at whole numbers, clamped at the border
static inline float4 lookup(global const float4 *map, int width, int height, float x, float y)
{
    x = clamp(x, 0.f, width - 1.f);
    y = clamp(y, 0.f, height - 1.f);
    int x0 = min((int)x, max(width - 2, 0)), y0 = min((int)y, max(height - 2, 0));
    int x1 = min(x0 + 1, width - 1), y1 = min(y0 + 1, height - 1);
    float fx = x - x0, fy = y - y0;
    float4 upper = mix(map[y0 * width + x0], map[y0 * width + x1], fx);
    float4 lower = mix(map[y1 * width + x0], map[y1 * width + x1], fx);
    return mix(upper, lower, fy);
}

static inline float lanczos_weight(float x)
{
    x = fabs(x);
    if (x < 1e-4f) return 1;
    if (x >= 4) return 0;
    float p = M_PI_F * x;
    return 4 * sin(p) * sin(p / 4) / (p * p);
}

// Sharp lookup in a photo (8x8 Lanczos), returned as linear light
static inline float4 lanczos(read_only image2d_t photo, float2 position)
{
    float2 whole = floor(position), rest = position - whole;
    int2 base = convert_int2(whole);
    float wx[8], wy[8], sum_x = 0, sum_y = 0;
    for (int k = 0; k < 8; k++) {
        wx[k] = lanczos_weight(k - 3 - rest.x);
        wy[k] = lanczos_weight(k - 3 - rest.y);
        sum_x += wx[k];
        sum_y += wy[k];
    }
    float4 colour = 0;
    for (int j = 0; j < 8; j++) {
        float4 row = 0;
        for (int i = 0; i < 8; i++) row += wx[i] * read_imagef(photo, NEAREST, base + (int2)(i - 3, j - 3));
        colour += wy[j] * row;
    }
    colour = clamp(colour / (sum_x * sum_y), 0.f, 1.f);
    return (float4)(to_linear(colour.x), to_linear(colour.y), to_linear(colour.z), 1);
}

// 1 between low and high, 0 outside, soft over one output pixel
static inline float inside(float position, float low, float high, float scale)
{
    return min(clamp((position - low) * scale + .5f, 0.f, 1.f), clamp((high - position) * scale + .5f, 0.f, 1.f));
}

// ==================================================================== drawing

// Add one photo to one tile of the result.
// source:     xy = position in the photo on the main surface, zw = on the raised surface
// correction: xyz = light factor, w = blend weight
// Both cover the photo's own piece of the result at working size. scale and photo_scale are output and photo
// pixels per working-size pixel. rects: raised areas in the result (left, right, top, bottom).
kernel void add_photo(read_only image2d_t photo, global const float4 *source, global const float4 *correction,
                      int piece_x, int piece_y, int piece_w, int piece_h, float scale, float photo_scale,
                      int tile_x, int tile_y, int tile_w, global const float4 *rects, int rect_count,
                      global float4 *sums)
{
    int column = get_global_id(0), row = get_global_id(1);
    float x = (tile_x + column + 0.5f) / scale, y = (tile_y + row + 0.5f) / scale;      // at working size
    if (x < piece_x || y < piece_y || x >= piece_x + piece_w || y >= piece_y + piece_h) return;

    float map_x = x - piece_x - 0.5f, map_y = y - piece_y - 0.5f;
    float4 factor = lookup(correction, piece_w, piece_h, map_x, map_y);
    if (factor.w <= 0.0005f) return;
    float4 position = lookup(source, piece_w, piece_h, map_x, map_y);

    float raised = 0;
    for (int k = 0; k < rect_count; k++) {
        float4 rect = rects[k];
        raised = max(raised, min(inside(x, rect.x, rect.y, scale), inside(y, rect.z, rect.w, scale)));
    }
    float centre = (photo_scale - 1) / 2;
    float4 colour = 0;
    if (raised < 1) colour += (1 - raised) * lanczos(photo, position.xy * photo_scale + centre);
    if (raised > 0) colour += raised * lanczos(photo, position.zw * photo_scale + centre);
    sums[row * tile_w + column] += (float4)(colour.xyz * factor.xyz, 1) * factor.w;
}

// ==================================================================== colour

// Straight up to the knee, then bending so that highlights never clip
static inline float shoulder(float x, float knee)
{
    return x > knee ? knee + (1 - knee) * (1 - exp(-(x - knee) / (1 - knee))) : x;
}

// Weighted sums -> (luma, red - luma, blue - luma, covered). offset and gain are working-size maps of the whole result
kernel void grade(global const float4 *sums, int tile_w, int tile_x, int tile_y, float scale,
                  global const float4 *offset, global const float4 *gain, int map_w, int map_h,
                  float4 factors, float knee, float shadows, float contrast, float saturation, global float4 *out)
{
    int column = get_global_id(0), row = get_global_id(1), i = row * tile_w + column;
    float4 sum = sums[i];
    float3 light = sum.xyz / max(sum.w, 1e-3f);
    float x = (tile_x + column + .5f) / scale - .5f, y = (tile_y + row + .5f) / scale - .5f;
    light = max((light - lookup(offset, map_w, map_h, x, y).xyz) * lookup(gain, map_w, map_h, x, y).xyz * factors.xyz, 0.f);
    light = (float3)(shoulder(light.x, knee), shoulder(light.y, knee), shoulder(light.z, knee));

    float3 colour = to_srgb((float4)(light, 0)).xyz;
    float luma = .114f * colour.x + .587f * colour.y + .299f * colour.z;
    float wanted = luma + shadows * luma * (1 - luma) * (1 - luma) * 2.f;       // lifts dark tones
    wanted = wanted + contrast * (wanted - .45f) * 4.f * wanted * (1 - wanted);
    float change = luma > 1e-4f ? wanted / luma : 1;
    colour *= change;
    out[i] = (float4)(wanted, (colour.z - wanted) * saturation, (colour.x - wanted) * saturation, sum.w > .01f);
}

// Colour speckle is removed at half size: 2x2 mean of the two colour differences...
kernel void chroma_half(global const float4 *in, int width, int height, global float2 *out, int half_width)
{
    int x = get_global_id(0) * 2, y = get_global_id(1) * 2;
    int x1 = min(x + 1, width - 1), y1 = min(y + 1, height - 1);
    float2 sum = in[y * width + x].yz + in[y * width + x1].yz + in[y1 * width + x].yz + in[y1 * width + x1].yz;
    out[get_global_id(1) * half_width + get_global_id(0)] = sum * .25f;
}

// ...then the median of 5x5
kernel void median5(global const float2 *in, int width, int height, global float2 *out)
{
    int x = get_global_id(0), y = get_global_id(1), count = 0;
    float2 v[25];
    for (int j = -2; j <= 2; j++)
        for (int i = -2; i <= 2; i++)
            v[count++] = in[clamp(y + j, 0, height - 1) * width + clamp(x + i, 0, width - 1)];
    for (int a = 0; a < 13; a++)                // sorted as far as the middle
        for (int b = a + 1; b < 25; b++) {
            float2 low = min(v[a], v[b]), high = max(v[a], v[b]);
            v[a] = low;
            v[b] = high;
        }
    out[y * width + x] = v[12];
}

// A fine and a wide blur of the luma at once; their difference is the detail that sharpening adds
static inline float2 two_gaussians(int k, float fine, float wide)
{
    return (float2)(exp(-.5f * k * k / (fine * fine)), exp(-.5f * k * k / (wide * wide)));
}

kernel void blur_luma_across(global const float4 *in, int width, float fine, float wide, global float2 *out)
{
    int x = get_global_id(0), y = get_global_id(1), reach = (int)ceil(3 * wide);
    float2 sum = 0, total = 0;
    for (int k = -reach; k <= reach; k++) {
        float2 weight = two_gaussians(k, fine, wide);
        sum += weight * in[y * width + clamp(x + k, 0, width - 1)].x;
        total += weight;
    }
    out[y * width + x] = sum / total;
}

kernel void blur_luma_down(global const float2 *in, int width, int height, float fine, float wide, global float2 *out)
{
    int x = get_global_id(0), y = get_global_id(1), reach = (int)ceil(3 * wide);
    float2 sum = 0, total = 0;
    for (int k = -reach; k <= reach; k++) {
        float2 weight = two_gaussians(k, fine, wide);
        sum += weight * in[clamp(y + k, 0, height - 1) * width + x];
        total += weight;
    }
    out[y * width + x] = sum / total;
}

// Put clean colour and sharpened luma together: RGBA bytes, alpha filled in later
kernel void finish(global const float4 *luma_chroma, int width, int height,
                   global const float2 *clean_chroma, int half_width, int half_height,
                   global const float2 *blurred, float sharpen, int denoise, global uchar4 *out)
{
    int x = get_global_id(0), y = get_global_id(1), i = y * width + x;
    float2 chroma = luma_chroma[i].yz;
    if (denoise) {                              // smooth enlargement of the half-size colour
        float2 sum = 0;
        float total = 0, fx = (x + .5f) / 2 - .5f, fy = (y + .5f) / 2 - .5f;
        int ix = (int)floor(fx), iy = (int)floor(fy);
        for (int b = -1; b <= 2; b++)
            for (int a = -1; a <= 2; a++) {
                float dx = ix + a - fx, dy = iy + b - fy, weight = exp(-(dx * dx + dy * dy) * .9f);
                int from_y = clamp(iy + b, 0, half_height - 1), from_x = clamp(ix + a, 0, half_width - 1);
                sum += weight * clean_chroma[from_y * half_width + from_x];
                total += weight;
            }
        chroma = sum / total;
    }
    float luma = luma_chroma[i].x + sharpen * (blurred[i].x - blurred[i].y);
    float red = luma + chroma.x, blue = luma + chroma.y;
    float green = luma - (.299f * chroma.x + .114f * chroma.y) / .587f;
    out[i] = convert_uchar4_sat_rte((float4)(red, green, blue, 1) * 255.f);
}
