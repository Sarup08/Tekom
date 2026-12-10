#pragma once
#include <string>
#include <vector>
#include <map>

namespace tekom {

/**
 * @brief One chat message as the server parses it (OpenAI/Anthropic shape).
 *
 * `content` is a plain string — the server's request parser only supports a
 * string content field; templates that need structured content (image lists)
 * are out of scope (the renderer fails loudly with "unsupported").
 */
struct ChatTemplateMessage {
    std::string role;
    std::string content;
};

/**
 * @brief Build the server's chat prompt from a message list.
 *
 * When a chat template is available (llama.cpp convention: the embedded
 * `tokenizer.chat_template`, or a sibling `tokenizer_config.json`) the prompt
 * is rendered through it with `add_generation_prompt=true`. On a rendering
 * failure (unsupported construct, malformed tag, missing data) the template
 * is skipped and the legacy hardcoded "role: content\n" format is used —
 * the same behavior as when no template is present (errors are not logged
 * here; the failing message is available through `render_chat_template`).
 *
 * @param chat_template  The template source (may be empty).
 * @param messages  Messages with role + string content; entries without
 *                  both are skipped (the callers already filter on empty).
 * @param template_kwargs_json  Forwarded to render_chat_template (may be empty).
 * @return The prompt string.
 */
std::string build_chat_prompt(const std::string& chat_template,
                             const std::vector<ChatTemplateMessage>& messages,
                             const std::string& template_kwargs_json = "");

/**
 * @brief Jinja2-3.1.6-semantics chat-template renderer.
 *
 * Parses the model's `tokenizer.chat_template` (as embedded in GGUF metadata
 * or a sibling tokenizer_config.json) and renders it against a list of
 * messages. Semantics pinned against jinja2 3.1.6 (oracle-verified byte-
 * identical vs python jinja2 on the real templates):
 *
 *   - literal text + `{{ expr }}` / `{% tag %}` interpolations, `{# comments #}`
 *   - whitespace control: `{%-`, `-%}`, `{{-`, `-}}`
 *   - `{% set var = expr %}` (inline + `{%- set x %}...{%- endset %}` block capture)
 *   - `{% for item in array %} ... {% else %} ... {% endfor %}` (multi-target
 *     `for k, v in ...`, filtered `for x in y if cond`)
 *   - `{% if expr %} ... {% elif expr %} ... {% else %} ... {% endif %}`
 *   - `{%- macro name(arg, arg2=default) %} ... {%- endmacro %}` + calls
 *     (positional/keyword/default args, recursion)
 *   - `{%- generation %} ... {%- endgeneration %}` (transparent, HF-style)
 *   - expressions: string/number/bool/none/list/tuple/dict literals, identifiers,
 *     attribute access (`a.b`, dot-paths), subscripts (`a['k']`, `a[0]`), slices
 *     (`a[1:]`, `a[1:2]`, `a[::-1]` — Python slice semantics, incl. negative steps),
 *     string concat `+`/`~`, comparisons, `in`/`not in`, `and`/`or`/`not`
 *     (short-circuit, operand-value), unary `-`, binary `**`, `+ - * / // %`,
 *     conditional expressions (`a if c else b`), parentheses
 *   - filters: trim/lstrip/rstrip (char-set args), upper/lower/capitalize/title,
 *     length, string, join, first/last, default (incl. boolean kwarg), replace,
 *     tojson (indent/sort_keys/separators/ensure_ascii kwargs, html-safe escaping),
 *     dictsort (case_sensitive/by/reverse), min/max (attribute, case_sensitive),
 *     map (filter-name or attribute), selectattr, items, list, int/float, safe,
 *     sort, reverse
 *   - `is` tests: defined/undefined/none/boolean/true/false/integer/float/number/
 *     string/mapping/sequence/iterable/escaped/in/sameas/divisibleby/odd/even/
 *     lower/upper (+ `not` prefix)
 *   - builtins: `raise_exception(msg)`, `strftime_now(fmt)`, `range`, `dict`, `namespace`
 *   - `loop.index` / `index0` / `length` / `first` / `last` / `previtem` / `nextitem`
 *     inside for (by filtered position)
 *   - `namespace()` (object with kwargs; `{% set ns.attr = v %}` mutates it)
 *   - special context variables: `messages` (array of the messages),
 *     `add_generation_prompt` (bool), `add_special_tokens` (bool)
 *   - extra context variables from `template_kwargs_json` (JSON object text;
 *     the llama.cpp `chat_template_kwargs` request field) — merged AFTER the
 *     three built-ins, so a same-named kwarg overrides the built-in (mirrors
 *     upstream's extra_context-over-context merge, common/chat.cpp)
 *   - explicit `none` vs missing `undefined` are distinct: explicit `none` renders
 *     "None" and fails iteration; missing id/attr renders "" and iterates empty.
 *     Missing mapping keys read through attribute access resolve to `undefined`;
 *     `.get()` returns `None` (jinja2 semantics).
 *
 * NOT supported (fails loudly with a runtime_error naming the construct):
 * `{% include %}`, `{% block %}`/inheritance, arbitrary named filters, content-
 * list messages (the server only sends string content; structured content is
 * out of scope).
 *
 * Output for lists / objects is rendered as a Python repr (single quotes);
 * strings as-is; booleans as True/False; floats/doubles as python repr;
 * numbers decimally.
 *
 * @param tmpl  The template source.
 * @param messages  Messages; must be non-empty (llama.cpp renders empty context
 *                  only via explicit user opt — the server always passes >= 1).
 * @param add_generation_prompt  Exposed as the `add_generation_prompt` context var.
 * @param add_special_tokens     Exposed as the `add_special_tokens` context var.
 * @param template_kwargs_json   Optional JSON object text whose members become
 *                  extra template context variables (scalars, arrays and
 *                  objects alike — e.g. a `reasoning_effort` string or a
 *                  `tools` list). Malformed JSON or a non-object top level
 *                  throws.
 * @return The rendered prompt string.
 * @throws std::runtime_error  on a parse/eval/unsupported-construct failure,
 *         or invalid `template_kwargs_json`.
 */
std::string render_chat_template(const std::string& tmpl,
                                 const std::vector<ChatTemplateMessage>& messages,
                                 bool add_generation_prompt = true,
                                 bool add_special_tokens = false,
                                 const std::string& template_kwargs_json = "");

} // namespace tekom
