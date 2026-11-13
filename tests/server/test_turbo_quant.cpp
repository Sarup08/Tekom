// Coverage:
//   turbo_quant_to_kv_cache_type — the --turbo-quant CLI vocabulary (D3):
//   bf16/fp16/f16/int8/int4 map to KV cache type names, case-insensitively;
//   unknown values throw (f32 and the raw q* names are not turbo options —
//   f32 is the no-flag default, the rest stay on --kv-cache-type).
// Run: ctest --output-on-failure
#include "tekom/server/server.h"

#include <stdexcept>
#include <string>

#include "tekom/test/test_common.h"

using namespace tekom;

TEST(turbo_quant_mapping) {
    CHECK(turbo_quant_to_kv_cache_type("bf16") == "bf16");
    CHECK(turbo_quant_to_kv_cache_type("fp16") == "f16");
    CHECK(turbo_quant_to_kv_cache_type("f16") == "f16");
    CHECK(turbo_quant_to_kv_cache_type("int8") == "q8_0");
    CHECK(turbo_quant_to_kv_cache_type("int4") == "q4_0");
    // Case-insensitive
    CHECK(turbo_quant_to_kv_cache_type("BF16") == "bf16");
    CHECK(turbo_quant_to_kv_cache_type("Fp16") == "f16");
    CHECK(turbo_quant_to_kv_cache_type("INT8") == "q8_0");
    CHECK(turbo_quant_to_kv_cache_type("Int4") == "q4_0");
}

TEST(turbo_quant_rejects_unknown) {
    for (const char* bad : {"f32", "fp32", "q8_0", "q4_0", "q5_0", "q4_1", "fp8_e5m2", "int2", ""}) {
        bool threw = false;
        try {
            turbo_quant_to_kv_cache_type(bad);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        CHECK(threw);
    }
}

TEST_MAIN()
