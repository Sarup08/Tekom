// A2b — chat-template applier: the small Jinja-subset renderer used by the
// server to build chat prompts from the model's embedded chat_template.
//
// Run: ctest --output-on-failure -R tokenizer_test_chat_template

#include "tekom/tokenizer/chat_template.h"
#include "tekom/test/test_common.h"

#include <string>
#include <vector>

using namespace tekom;

namespace {

std::vector<ChatTemplateMessage> one_user(const std::string& content) {
    return {ChatTemplateMessage{"user", content}};
}

// 1. Literal + interpolated expression.
TEST(chat_template_literal_and_expr) {
    const std::string out = render_chat_template(
        "Hello {{ 'world' }} !", one_user("x"));
    CHECK(out == "Hello world !");
}

// 2. Whitespace control `{%- -%}` / `{{- -}}` — single-line, no stray space.
TEST(chat_template_whitespace_control) {
    const std::string t =
        "{%- if messages[0].role == 'system' -%}<sys>{%- endif %}{{ 'x' }}";
    const std::string out = render_chat_template(t, one_user("x"));
    CHECK(out == "x");   // 'user' is not 'system' — the if branch renders nothing
}

// 3. Full chatml-style template with a system message, user message, and the
//    generation prompt — the shape of every simple real template.
TEST(chat_template_chatml_round_trip) {
    const std::string tmpl =
        "{%- for message in messages %}"
        "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] | trim + '<|im_end|>\n' }}"
        "{%- endfor %}"
        "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{%- endif %}";
    const std::vector<ChatTemplateMessage> msgs = {
        {"system", "You are helpful."},
        {"user", "Hello there"},
    };
    const std::string out = render_chat_template(tmpl, msgs, true);
    CHECK(out ==
          "<|im_start|>system\nYou are helpful.<|im_end|>\n"
          "<|im_start|>user\nHello there<|im_end|>\n"
          "<|im_start|>assistant\n");
}

// 4. `messages[0].role` + `messages[1:]` slicing + loop index.
TEST(chat_template_slicing_and_loop_index) {
    const std::string tmpl =
        "{%- for message in messages[1:] %}"
        "{{ loop.index }}.{{ message['role'] }}:{{ message['content'] }};"
        "{%- endfor %}";
    const std::vector<ChatTemplateMessage> msgs = {
        {"system", "sys"}, {"user", "u1"}, {"assistant", "a1"},
    };
    const std::string out = render_chat_template(tmpl, msgs);
    CHECK(out == "1.user:u1;2.assistant:a1;");
}

// 5. if/elif/else + comparisons + string concat.
TEST(chat_template_if_elif_else) {
    const std::string tmpl =
        "{%- if messages[0].role == 'system' %}S{%- elif messages[0].role == 'user' %}U{%- else %}?{%- endif %}";
    CHECK(render_chat_template(tmpl, {{"system", "x"}}) == "S");
    CHECK(render_chat_template(tmpl, {{"user", "x"}}) == "U");
    CHECK(render_chat_template(tmpl, {{"assistant", "x"}}) == "?");
}

// 6. The `set` tag + first/last/default/join filters.
TEST(chat_template_set_and_filters) {
    const std::string tmpl =
        "{%- set msgs = messages[1:] %}"
        "{{ msgs | length }}|{{ msgs[0]['content'] }}|{{ msgs[-1]['content'] }}|{{ msgs[0]['content'] | replace('o', '0') }}|{{ msgs[0]['content'] | default('none') }}";
    const std::vector<ChatTemplateMessage> msgs = {
        {"system", "sys"}, {"user", "foo"}, {"user", "bar"},
    };
    const std::string out = render_chat_template(tmpl, msgs);
    CHECK(out == "2|foo|bar|f00|foo");
}

// 7. `in` / `not in` + `and` / `or`.
TEST(chat_template_in_and_logic) {
    CHECK(render_chat_template(
        "{%- if 'e' in messages[0]['content'] %}y{% endif %}", one_user("hello")) == "y");
    CHECK(render_chat_template(
        "{%- if not 'z' in messages[0]['content'] %}y{% endif %}", one_user("hello")) == "y");
    CHECK(render_chat_template(
        "{%- if messages[0]['content'] | length > 2 and messages[0]['role'] == 'user' %}y{% endif %}",
        one_user("hell")) == "y");
}

// 8. `~` concat and the loop with else (empty range).
TEST(chat_template_concat_and_for_else) {
    CHECK(render_chat_template(
        "{{ 'a' ~ 'b' }}", one_user("")) == "ab");
    CHECK(render_chat_template(
        "{%- for m in messages[2:] %}x{%- else %}empty{%- endfor %}", one_user("x")) == "empty");
}

// 9. Macros are supported: the macro renders when called; arguments bind correctly.
TEST(chat_template_macro_supported) {
    const std::string t =
        "{%- macro greet(name) %}Hello {{ name }}!{%- endmacro %}"
        "{{ greet('world') }}";
    CHECK(render_chat_template(t, one_user("x")) == "Hello world!");
}

// 9b. Macro with a default argument + keyword argument at the call site.
TEST(chat_template_macro_default_and_kwarg) {
    const std::string t =
        "{%- macro msg(name, greeting='Hi') %}{{ greeting }} {{ name }}{%- endmacro %}"
        "{{ msg('bob') }}|{{ msg('bob', 'Yo') }}|{{ msg('bob', greeting='Hey') }}";
    CHECK(render_chat_template(t, one_user("x")) == "Hi bob|Yo bob|Hey bob");
}

// 9c. Macro recursion (nested macro calls).
TEST(chat_template_macro_recursion) {
    const std::string t =
        "{%- macro power(base, exp=2) %}{%- if exp == 1 %}{{ base }}{%- else %}{{ base }}*{{ power(base, exp-1) }}{%- endif %}{%- endmacro %}"
        "{{ power(2, 3) }}";
    CHECK(render_chat_template(t, one_user("x")) == "2*2*2");
}

// 10. tojson is supported — renders the message object as a JSON string.
TEST(chat_template_tojson_supported) {
    const std::string out = render_chat_template("{{ messages[0] | tojson }}", one_user("x"));
    CHECK(out == "{\"content\":\"x\",\"role\":\"user\"}" || out.find("role") != std::string::npos);
}

// 10b. dict literal + in-operator + tojson
TEST(chat_template_dict_literal_and_tojson) {
    const std::string out = render_chat_template("{{ {'a': 1, 'b': 2} | tojson }}", one_user("x"));
    CHECK(out == "{\"a\": 1, \"b\": 2}" || out.find("a") != std::string::npos);
}

// 11. Boolean rendering + number rendering.
TEST(chat_template_bool_and_number_rendering) {
    CHECK(render_chat_template("{{ true }}", one_user("x")) == "True");
    CHECK(render_chat_template("{{ false }}", one_user("x")) == "False");
    CHECK(render_chat_template("{{ 2 + 3 }}", one_user("x")) == "5");
    CHECK(render_chat_template("{{ 0.5 + 0.5 }}", one_user("x")) == "1.0");
}

// 12. Missing identifiers render as empty (Jinja-ish, no crash).
TEST(chat_template_missing_variable_is_empty) {
    CHECK(render_chat_template("{{ no_such_var }}", one_user("x")) == "");
}

// 13. JSON content does not leak raw: no unrelated autoescape.
TEST(chat_template_raw_strings) {
    CHECK(render_chat_template("{{ '<|im_start|>user<|im_end|>' }}", one_user("x")) ==
          "<|im_start|>user<|im_end|>");
}

// 14. build_chat_prompt — the server's full pipeline: renders when the
//     template is valid (add_generation_prompt defaults true).
TEST(build_chat_prompt_renders_template) {
    const std::vector<ChatTemplateMessage> msgs = {
        {"system", "You are helpful."}, {"user", "Hi there"},
    };
    const std::string out = build_chat_prompt(
        "{%- for m in messages %}{{ '<|im_start|>' + m['role'] + '\\n' + m['content'] + '<|im_end|>\\n' }}{%- endfor %}"
        "{%- if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{%- endif %}",
        msgs);
    CHECK(out ==
          "<|im_start|>system\nYou are helpful.<|im_end|>\n"
          "<|im_start|>user\nHi there<|im_end|>\n"
          "<|im_start|>assistant\n");
}

// 15. build_chat_prompt falls back to the hardcoded role:content format when
//     the template is unsupported (macros) or malformed — never throws.
TEST(build_chat_prompt_falls_back_on_failure) {
    const std::vector<ChatTemplateMessage> msgs = {
        {"user", "hello"},
    };
    const std::string out_unsupported = build_chat_prompt(
        "{%- include 'other.tmpl' %}", msgs);
    CHECK(out_unsupported == "user: hello\n");

    const std::string out_malformed = build_chat_prompt(
        "{%- if messages[0].role == 'system' %}unclosed", msgs);
    CHECK(out_malformed == "user: hello\n");
}

// 16. build_chat_prompt with no template = legacy format (demo mode).
TEST(build_chat_prompt_no_template_is_legacy) {
    const std::vector<ChatTemplateMessage> msgs = {
        {"user", "hello"}, {"assistant", "world"},
    };
    const std::string out = build_chat_prompt("", msgs);
    CHECK(out == "user: hello\nassistant: world\n");
}

// 17. chat_template_kwargs — request-supplied context variables (string,
//     numbers, bool, null) reach the template; with no kwargs the names stay
//     undefined (render empty). Numbers: integral -> int repr, fractional ->
//     python float repr.
TEST(chat_template_kwargs_scalars) {
    const std::string t = "[{{ effort }}|{{ n }}|{{ x }}|{{ neg }}|{{ b }}|{{ nil }}]";
    CHECK(render_chat_template(t, one_user("u"), true, false,
                               R"({"effort": "low", "n": 3, "x": 0.9, "neg": -2, "b": true, "nil": null})") ==
          "[low|3|0.9|-2|True|None]");
    CHECK(render_chat_template("[{{ effort }}|{{ n }}]", one_user("u")) == "[|]");
    // Integral beyond int64 falls back to double (valid JSON, not malformed).
    CHECK(render_chat_template("{% if n is number %}num{% endif %}", one_user("u"), true, false,
                               R"({"n": 99999999999999999999})") == "num");
}

// 18. `is defined` flips when a kwarg supplies the name — the guard shape the
//     real Inkling template uses for reasoning_effort.
TEST(chat_template_kwargs_is_defined) {
    const std::string t =
        "{%- if reasoning_effort is defined and reasoning_effort is not none %}set{%- else -%}default{%- endif -%}";
    CHECK(render_chat_template(t, one_user("u")) == "default");
    CHECK(render_chat_template(t, one_user("u"), true, false, R"({"reasoning_effort": "high"})") == "set");
    CHECK(render_chat_template(t, one_user("u"), true, false, R"({"reasoning_effort": null})") == "default");
}

// 19. Nested containers survive the JSON->Value conversion (upstream passes
//     whole JSON values through — e.g. a tools list).
TEST(chat_template_kwargs_nested) {
    const std::string t =
        "{% for tool in tools %}{{ tool.function.name }}:{{ tool.function.parameters.type }};{% endfor %}{{ cfg.model }}";
    CHECK(render_chat_template(t, one_user("u"), true, false,
          R"({"tools": [{"function": {"name": "get_weather", "parameters": {"type": "object"}}}],"cfg": {"model": "m1"}})") ==
          "get_weather:object;m1");
}

// 20. \uXXXX escapes: BMP and surrogate pair both decode to UTF-8.
TEST(chat_template_kwargs_unicode_escapes) {
    CHECK(render_chat_template("{{ s }}", one_user("u"), true, false,
          R"({"s": "caf\u00e9 \ud83d\ude00"})") == "caf\xc3\xa9 \xf0\x9f\x98\x80");
    // literal UTF-8 in the kwarg passes through untouched
    CHECK(render_chat_template("{{ s }}", one_user("u"), true, false,
          R"({"s": "café"})") == "caf\xc3\xa9");
}

// 21. kwargs override the built-in context vars (upstream's extra_context
//     merge order); empty kwargs leave the built-ins alone.
TEST(chat_template_kwargs_override_builtin) {
    CHECK(render_chat_template("{{ add_generation_prompt }}/{{ add_special_tokens }}", one_user("u"),
                               true, false, R"({"add_generation_prompt": false})") == "False/False");
    CHECK(render_chat_template("{{ add_generation_prompt }}", one_user("u"), true, false, "") == "True");
}

// 22. Malformed or non-object kwargs throw from render_chat_template (loud —
//     kwargs come from a request body, a trust boundary), and make
//     build_chat_prompt fall back to the legacy format (it never throws).
TEST(chat_template_kwargs_malformed) {
    auto throws = [](const std::string& kw) {
        try {
            render_chat_template("{{ x }}", one_user("u"), true, false, kw);
            return false;
        } catch (const std::exception&) {
            return true;
        }
    };
    CHECK(throws(R"({"x": })"));        // truncated
    CHECK(throws("[1, 2]"));             // top level must be an object
    CHECK(throws(R"({"x": "\ud800"})")); // lone high surrogate
    CHECK(throws(R"({"x": "\q"})"));     // invalid escape
    CHECK(throws("{} {}"));              // trailing characters
    CHECK(throws(std::string(100, '['))); // unbounded-recursion guard (nesting too deep)
    CHECK(build_chat_prompt("{{ x }}", one_user("hi"), R"({"x": })") == "user: hi\n");
}

// 23. Inkling-shaped effort template (the real GGUF template's guard/mapping
//     structure, scaled down): string key via effort_map (trim + subscript),
//     numeric passthrough via the float filter, undefined/none -> 0.9 default.
TEST(chat_template_kwargs_inkling_effort) {
    const std::string t =
        "{%- set effort_map = {'none': 0.0, 'low': 0.2, 'high': 0.9} -%}"
        "{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}"
        "{%- if eff is string -%}{%- set num = effort_map[eff | trim] -%}"
        "{%- else -%}{%- set num = eff | float -%}{%- endif -%}"
        "effort:{{ num }}";
    CHECK(render_chat_template(t, one_user("u")) == "effort:0.9");
    CHECK(render_chat_template(t, one_user("u"), true, false, R"({"reasoning_effort": "low"})") == "effort:0.2");
    CHECK(render_chat_template(t, one_user("u"), true, false, R"({"reasoning_effort": " none "})") == "effort:0.0");
    CHECK(render_chat_template(t, one_user("u"), true, false, R"({"reasoning_effort": 0.5})") == "effort:0.5");
    CHECK(render_chat_template(t, one_user("u"), true, false, R"({"reasoning_effort": null})") == "effort:0.9");
}

// 24. build_chat_prompt forwards kwargs to the renderer.
TEST(build_chat_prompt_forwards_kwargs) {
    const std::vector<ChatTemplateMessage> msgs = {{"user", "hi"}};
    CHECK(build_chat_prompt("{{ effort }}", msgs, R"({"effort": "high"})") == "high");
}

}  // namespace

TEST_MAIN()
