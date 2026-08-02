#include "mlx_engine/tokenizer/json_parser.h"
#include <iostream>
#include <cassert>

using namespace mlx_engine;

void test_basic_types() {
    // Test null
    JsonValue null_val;
    assert(null_val.is_null());
    assert(null_val.as_string() == "");

    // Test bool
    JsonValue bool_true(true);
    assert(bool_true.is_bool());
    assert(bool_true.as_bool() == true);

    JsonValue bool_false(false);
    assert(bool_false.is_bool());
    assert(bool_false.as_bool() == false);

    // Test number
    JsonValue num_int(42);
    assert(num_int.is_number());
    assert(num_int.as_int() == 42);

    JsonValue num_double(3.14);
    assert(num_double.is_number());
    assert(num_double.as_double() > 3.13 && num_double.as_double() < 3.15);

    // Test string
    JsonValue str("hello");
    assert(str.is_string());
    assert(str.as_string() == "hello");
}

void test_array() {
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

    assert(arr.is_array());
    assert(arr.size() == 4);
    assert(arr[0].as_int() == 1);
    assert(arr[1].as_double() > 1.99 && arr[1].as_double() < 2.01);
    assert(arr[2].as_string() == "three");
    assert(arr[3].as_bool() == true);
}

void test_object() {
    JsonValue name_val("Alice");
    JsonValue age_val(30);
    JsonValue active_val(true);

    JsonValue::ObjectType obj_data;
    obj_data["name"] = name_val;
    obj_data["age"] = age_val;
    obj_data["active"] = active_val;

    JsonValue obj;
    obj.set_object(std::move(obj_data));

    assert(obj.is_object());
    assert(obj.size() == 3);
    assert(obj["name"].as_string() == "Alice");
    assert(obj["age"].as_int() == 30);
    assert(obj["active"].as_bool() == true);
    assert(obj["missing"].is_null());
}

void test_parser() {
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

    assert(parsed.is_object());
    assert(parsed["name"].as_string() == "test");
    assert(parsed["version"].as_double() > 1.49 && parsed["version"].as_double() < 1.51);
    assert(parsed["enabled"].as_bool() == true);
    assert(parsed["tags"].is_array());
    assert(parsed["tags"].size() == 3);
    assert(parsed["tags"][0].as_string() == "a");
    assert(parsed["nested"].is_object());
    assert(parsed["nested"]["key"].as_string() == "value");
    assert(parsed["nested"]["number"].as_int() == 42);
    assert(parsed["null_val"].is_null());
}

void test_parser_errors() {
    // Test invalid JSON
    try {
        JsonParser::parse("{invalid}");
        assert(false && "Should have thrown");
    } catch (const std::runtime_error& e) {
        // Expected
    }

    // Test unterminated string
    try {
        JsonParser::parse(R"({"key": "unterminated)");
        assert(false && "Should have thrown");
    } catch (const std::runtime_error& e) {
        // Expected
    }
}

void test_escape_sequences() {
    std::string json = R"({"text": "line1\nline2\ttab"})";
    JsonValue parsed = JsonParser::parse(json);
    std::string expected = "line1\nline2\ttab";
    assert(parsed["text"].as_string() == expected);
}

int main() {
    std::cout << "Running JSON parser tests..." << std::endl;

    test_basic_types();
    std::cout << "  ✓ Basic types" << std::endl;

    test_array();
    std::cout << "  ✓ Array" << std::endl;

    test_object();
    std::cout << "  ✓ Object" << std::endl;

    test_parser();
    std::cout << "  ✓ Parser" << std::endl;

    test_parser_errors();
    std::cout << "  ✓ Error handling" << std::endl;

    test_escape_sequences();
    std::cout << "  ✓ Escape sequences" << std::endl;

    std::cout << "All tests passed!" << std::endl;
    return 0;
}
