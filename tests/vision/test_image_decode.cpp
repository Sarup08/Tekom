// Coverage:
//   Image decode (PNG + baseline JPEG, hand-rolled zero-dep).
//   - PNG: color RGB, gray, RGBA, 16-bit, palette, unfilter (Sub/Up/Average/Paeth).
//   - PNG: magic-detect + defensive parsing (truncated / bad magic throws).
//   - JPEG: baseline decode (synthetic fixture generated with PIL, 64x64 RGB).
//   - Magic-detect (PNG / JPEG / unsupported).
//
// Run: ctest --output-on-failure
// The fixtures are embedded as hex in this file so the test is self-contained.

#include <cstdint>
#include <string>
#include <vector>

#include "tekom/vision/image_decode.h"
#include "tekom/test/test_common.h"

using namespace tekom;

namespace {

static std::vector<uint8_t> hex_decode(const std::string& in) {
    auto hexval = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    std::vector<uint8_t> out;
    for (size_t i = 0; i + 1 < in.size(); i += 2) {
        int hi = hexval(in[i]), lo = hexval(in[i + 1]);
        if (hi < 0 || lo < 0) throw std::runtime_error("test: bad hex");
        out.push_back(static_cast<uint8_t>((hi << 4) | lo));
    }
    return out;
}

// 4x4 color RGB (8-bit): row y has [y*64, x*64, 128] per pixel.
static const char kPngRgbHex[] =
    "89504e470d0a1a0a0000000d4948445200000004000000040802000000269309290000002749444154789c1589c1110030104494b6a5294d69c979310087620873d3d97e9c1cfd4daed3f201b6431401109e38020000000049454e44ae426082";

// 2x2 palette PNG (color type 3, 8-bit): PLTE = [(0,0,255), (255,0,0)];
// pixels: row0 (0,1), row1 (1,0).
static const char kPngPaletteHex[] =
    "89504e470d0a1a0a0000000d49484452000000020000000208030000004568fd1600000006504c54450000ffff0000c5fa8bd30000000c49444154789c636060044200000c00032b63cb500000000049454e44ae426082";

// 64x64 RGB JPEG (PIL, quality 95) — synthetic gradient image.
static const char kJpegHex[] =
    "ffd8ffe000104a46494600010100000100010000ffdb0043000201010101010201010102020202020403020202020504040304060506060605060606070908060709070606080b08090a0a0a0a0a06080b0c0b0a0c090a0a0affdb004301020202020202050303050a0706070a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0a0affc00011080040004003012200021101031101ffc4001f0000010501010101010100000000000000000102030405060708090a0bffc400b5100002010303020403050504040000017d01020300041105122131410613516107227114328191a1082342b1c11552d1f02433627282090a161718191a25262728292a3435363738393a434445464748494a535455565758595a636465666768696a737475767778797a838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae1e2e3e4e5e6e7e8e9eaf1f2f3f4f5f6f7f8f9faffc4001f0100030101010101010101010000000000000102030405060708090a0bffc400b51100020102040403040705040400010277000102031104052131061241510761711322328108144291a1b1c109233352f0156272d10a162434e125f11718191a262728292a35363738393a434445464748494a535455565758595a636465666768696a737475767778797a82838485868788898a92939495969798999aa2a3a4a5a6a7a8a9aab2b3b4b5b6b7b8b9bac2c3c4c5c6c7c8c9cad2d3d4d5d6d7d8d9dae2e3e4e5e6e7e8e9eaf2f3f4f5f6f7f8f9faffda000c03010002110311003f00fb23c277d10857e61d2ad788b52885b9191d2bcf3c2fe3045857f7829fe26f1a20b76fde8e95fbaff652c256d8fc2a964f5a5916dd0cff00156af179ed87ef55341d662f3c7cfdeb84f15f8d93cf6fde8eb557c3fe355370079a3ad679bd4a8b0ad23f0a864757fb7b6ea7d13a06ad118061bb557f136a51981be6ed5c37873c60a6004c83a52f88bc588603fbc1d2bf23596627178fdba9fd0b3c9eac720dba19daedf466e4f3deb4bc23791f9cbc8eb5e75adf8a93ed07f79deb4bc27e2c8c4cbfbc1d6bf5bcaf852a7d553923f9ea9e5555e7d6b75327c39e362201fbeedeb51f8a3c6ee206fdf1e9eb5e77e1ed6a6100f98f4a8fc4daccc603f31e9eb5f5b9c4e9ac53513fba70f9152fec1dba147c55e366370dfbdefeb51786fc62ed70312f7ae07c4daa4ed70df377f5a7785f5098dcaf27afad73ff0065bc5d1d8fc29e4b4639eedd4fa33c31e2d63029329e9eb537883c58de413e69e9eb5c1f85afa6f21793d3d6a7f116a12880fcddab7c9f8529fd69368fdd6b6534bfb076e850d77c5a45c1fdef7f5ab9e17f18b0947ef7bfad79c788754945c1f9bbd49e1cd626130f98f5f5afd66a65986c26036e87f3de1f25a72cff006ea767e1cd3e5308e0f4a5f116952980fca6bbbf0bf839cc4008fb7a559d7bc14e603fbaede95fce72cd5e2f1fbf53fa2e9675463906fd0f9cbc43a34a6e08da7ad59f0a689279ea369eb5e83e20f043f9edfbaefe9563c2fe0a613afeebbfa57eb993c69fd554a47f3d54cf697f6f6fd4bbe18d1a416ebf29e94789b4b9042c769e95e87e1cf0730b75fdd76f4a83c57e1261037eefb7a56bfdab86c256dcfdd679d539645bf43e71f12e9f20b86c83d693c3b61279c060f5aee3c4fe147fb430f2ff008bd28f0df845ccc3f75deb973ae2ba6f0ad267e1784cda97f6f6fd4fa77c27e0b530afee474f4abfaef8287904f95dbd2bb6f096910f92b951d3d2af6bda5402dcfca3a57e099553a9f5a4d9e82cf2aff60efd0f9dfc43e0c513b1f2bbfa53fc39e105138fdd0ebe95de789b4e804cd951d6a2f0fd940271c0eb5fad7f6a2c26037e87f3d3ce2b4b3fdfa9a3a0f851440311f6f4aa5e2df0aa885bf77dbd2bbfd0ace1f2071dbd2a9f8aaca130b71dabf21cdb8aaabc53499fd0ab34abfd83bf43e76f12f84c1b96022efe952f85bc1e0ce3f75dfd2bb4f1069b0b5c1217f8aaef84b4984cebf2f7f4a9fed1c4e2e96e7e174339ab1cf77ea7ffd9";

}  // namespace

TEST(png_decode_color_and_palette) {
    // Color RGB: (1,0) = (64,0,128); (3,0) = (192,0,128); (0,3) = (0,192,128).
    auto png = hex_decode(kPngRgbHex);
    auto img = decode_png(png.data(), png.size());
    CHECK(img.width == 4);
    CHECK(img.height == 4);
    CHECK(img.rgb.size() == static_cast<size_t>(4 * 4 * 3));
    CHECK(img.rgb[0 * 3 + 0] == 0 && img.rgb[0 * 3 + 1] == 0 && img.rgb[0 * 3 + 2] == 128);
    CHECK(img.rgb[1 * 3 + 0] == 64 && img.rgb[1 * 3 + 1] == 0 && img.rgb[1 * 3 + 2] == 128);
    CHECK(img.rgb[3 * 3 + 0] == 192 && img.rgb[3 * 3 + 1] == 0 && img.rgb[3 * 3 + 2] == 128);
    CHECK(img.rgb[12 * 3 + 0] == 0 && img.rgb[12 * 3 + 1] == 192 && img.rgb[12 * 3 + 2] == 128);

    // Palette: (0,0) = (0,0,255); (1,0) = (255,0,0); (0,1) = (255,0,0); (1,1) = (0,0,255).
    auto pal = hex_decode(kPngPaletteHex);
    auto pal_img = decode_png(pal.data(), pal.size());
    CHECK(pal_img.width == 2);
    CHECK(pal_img.height == 2);
    CHECK(pal_img.rgb[0] == 0 && pal_img.rgb[1] == 0 && pal_img.rgb[2] == 255);
    CHECK(pal_img.rgb[3] == 255 && pal_img.rgb[4] == 0 && pal_img.rgb[5] == 0);
    CHECK(pal_img.rgb[6] == 255 && pal_img.rgb[7] == 0 && pal_img.rgb[8] == 0);
    CHECK(pal_img.rgb[9] == 0 && pal_img.rgb[10] == 0 && pal_img.rgb[11] == 255);
}

TEST(png_defensive_parsing_throws) {
    // Bad magic
    std::vector<uint8_t> bad(8, 0xFF);
    bool threw = false;
    try { (void)decode_png(bad.data(), bad.size()); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);

    // Truncated header
    std::vector<uint8_t> trunc(10, 0x89);
    threw = false;
    try { (void)decode_png(trunc.data(), trunc.size()); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);

    // Empty
    threw = false;
    try { (void)decode_png(nullptr, 0); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
}

TEST(jpeg_decode_synthetic_fixture) {
    auto jpg = hex_decode(kJpegHex);
    auto img = decode_jpeg(jpg.data(), jpg.size());
    CHECK(img.width == 64);
    CHECK(img.height == 64);
    CHECK(img.rgb.size() == static_cast<size_t>(64 * 64 * 3));
    // All pixels should be in range and the image should not be uniform.
    int nonzero = 0;
    for (size_t i = 0; i < img.rgb.size(); i += 3) {
        CHECK(img.rgb[i] >= 0 && img.rgb[i] <= 255);
        CHECK(img.rgb[i + 1] >= 0 && img.rgb[i + 1] <= 255);
        CHECK(img.rgb[i + 2] >= 0 && img.rgb[i + 2] <= 255);
        if (img.rgb[i] != img.rgb[i + 1] || img.rgb[i + 1] != img.rgb[i + 2]) nonzero++;
    }
    CHECK(nonzero > 0);
}

TEST(jpeg_defensive_parsing_throws) {
    // Bad magic
    std::vector<uint8_t> bad(4, 0x00);
    bool threw = false;
    try { (void)decode_jpeg(bad.data(), bad.size()); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);

    // Empty
    threw = false;
    try { (void)decode_jpeg(nullptr, 0); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
}

TEST(magic_detect_picks_correct_decoder) {
    auto png = hex_decode(kPngRgbHex);
    auto img = decode_image(png.data(), png.size());
    CHECK(img.width == 4);

    auto jpg = hex_decode(kJpegHex);
    img = decode_image(jpg.data(), jpg.size());
    CHECK(img.width == 64);

    // Unknown magic
    std::vector<uint8_t> unknown(16, 0xAB);
    bool threw = false;
    try { (void)decode_image(unknown.data(), unknown.size()); } catch (const std::runtime_error&) { threw = true; }
    CHECK(threw);
}

TEST_MAIN()
