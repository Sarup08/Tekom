// Coverage:
//   json_parser.h | JsonValue, JsonParser | parse + typed accessors (is/as) on every JsonValue type
// Run: ctest --output-on-failure
#include "tekom/tokenizer/json_parser.h"
#include <iostream>
#include "tekom/test/test_common.h"

using namespace tekom;

// --- Group: JsonValue typed accessors ---

TEST(basic_types) {
    // null
    JsonValue null_val;
    CHECK(null_val.is_null());
    CHECK(null_val.as_string() == "");

    // bool
    JsonValue bool_true(true);
    CHECK(bool_true.is_bool());
    CHECK(bool_true.as_bool() == true);

    JsonValue bool_false(false);
    CHECK(bool_false.is_bool());
    CHECK(bool_false.as_bool() == false);

    // number
    JsonValue num_int(42);
    CHECK(num_int.is_number());
    CHECK(num_int.as_int() == 42);

    JsonValue num_double(3.14);
    CHECK(num_double.is_number());
    CHECK(num_double.as_double() > 3.13 && num_double.as_double() < 3.15);

    // string
    JsonValue str("hello");
    CHECK(str.is_string());
    CHECK(str.as_string() == "hello");
}

TEST(array) {
    JsonValue v1(1);
    JsonValue v2(2.0);
    JsonValue v3("three");
    JsonValue v4(true);

    JsonValue::ArrayType arr_data;
    arr_data.push_back(v1);
    arr_data.push_back(v2);
    arr_data.push_back(v3);
    arr_data.push_back(v4);

    JsonValue arr;
    arr.set_array(std::move(arr_data));

    CHECK(arr.is_array());
    CHECK(arr.size() == 4);
    CHECK(arr[0].as_int() == 1);
    CHECK(arr[1].as_double() > 1.99 && arr[1].as_double() < 2.01);
    CHECK(arr[2].as_string() == "three");
    CHECK(arr[3].as_bool() == true);
}

TEST(object) {
    JsonValue name_val("Alice");
    JsonValue age_val(30);
    JsonValue active_val(true);

    JsonValue::ObjectType obj_data;
    obj_data["name"] = name_val;
    obj_data["age"] = age_val;
    obj_data["active"] = active_val;

    JsonValue obj;
    obj.set_object(std::move(obj_data));

    CHECK(obj.is_object());
    CHECK(obj.size() == 3);
    CHECK(obj["name"].as_string() == "Alice");
    CHECK(obj["age"].as_int() == 30);
    CHECK(obj["active"].as_bool() == true);
    CHECK(obj["missing"].is_null());
}

TEST(parser) {
    std::string json = R"({
        "name": "test",
        "version": 1.5,
        "enabled": true,
        "tags": ["a", "b", "c"],
        "nested": {
            "key": "value",
            "number": 42
        },
        "null_val": null
    })";

    JsonValue parsed = JsonParser::parse(json);

    CHECK(parsed.is_object());
    CHECK(parsed["name"].as_string() == "test");
    CHECK(parsed["version"].as_double() > 1.49 && parsed["version"].as_double() < 1.51);
    CHECK(parsed["enabled"].as_bool() == true);
    CHECK(parsed["tags"].is_array());
    CHECK(parsed["tags"].size() == 3);
    CHECK(parsed["tags"][0].as_string() == "a");
    CHECK(parsed["nested"].is_object());
    CHECK(parsed["nested"]["key"].as_string() == "value");
    CHECK(parsed["nested"]["number"].as_int() == 42);
    CHECK(parsed["null_val"].is_null());
}

TEST(parser_errors) {
    EXPECT_THROW(JsonParser::parse("{invalid}"), std::runtime_error);
    EXPECT_THROW(JsonParser::parse(R"({"key": "unterminated)"), std::runtime_error);
}

TEST(escape_sequences) {
    std::string json = R"({"text": "line1\nline2\ttab"})";
    JsonValue parsed = JsonParser::parse(json);
    std::string expected = "line1\nline2\ttab";
    CHECK(parsed["text"].as_string() == expected);
}

TEST_MAIN();
