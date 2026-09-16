// <One-line: what this test proves>
//
// Coverage:
//   - valid input:   <what is asserted>
//   - invalid input: <what is asserted>
//   - edge/corner:   <what is asserted>
//   - error path:    <what is asserted>
//
// Run: ctest --output-on-failure

#include "tekom/test/test_common.h"

using namespace tekom;

// --- Group: <area> ---

TEST(<scenario_valid>) {
    // Setup
    auto actual = /* ... */ 0;
    auto expected = /* ... */ 0;

    // Act
    // (already above, or call the unit under test here)

    // Assert
    REQUIRE(actual == expected);
    EXPECT_EQ(actual, expected);
}

TEST(<scenario_edge>) {
    // Setup / Act / Assert for an edge or corner value.
    // Use CHECK for independent assertions that should all run.
    CHECK(/* ... */ true);
}

TEST(<scenario_error>) {
    // Error path: assert the unit throws (or returns the error sentinel).
    // See test_common.h for an EXPECT_THROW helper; add one if unused.
    CHECK(/* ... */ true);
}

TEST_MAIN()
