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
 * @return The prompt string.
 */
std::string build_chat_prompt(const std::string& chat_template,
                             const std::vector<ChatTemplateMessage>& messages);

/**
 * @brief Small Jinja-subset chat-template renderer.
 *
 * Parses the model's `tokenizer.chat_template` (as embedded in GGUF metadata
 * or a sibling tokenizer_config.json) and renders it against a list of
 * messages. This is deliberately NOT a full Jinja port — it covers the
 * constructs that real chat templates use:
 *
 *   - literal text + `{{ expr }}` / `{% tag %}` interpolations
 *   - whitespace control: `{%-`, `-%}`, `{{-`, `-}}`
 *   - `{% set var = expr %}`
 *   - `{% for item in array %} ... {% else %} ... {% endfor %}`
 *   - `{% if expr %} ... {% elif expr %} ... {% else %} ... {% endif %}`
 *   - expressions: string/number/bool/none literals, identifiers, `a.b`,
 *     `a['key']`, `a[0]`, slices `a[1:]`, `a[1:2]`, `a[:2]`
 *   - operators: `+`, `~`, `-`, `*`, `/`, `%`, `==`, `!=`, `<`, `<=`, `>`, `>=`,
 *     `in`, `not in`, `and`, `or`, `not`, unary `-`, parentheses
 *   - filters: trim, lstrip, rstrip, replace(a, b), upper, lower, length,
 *     join(sep), first, last, default(v)
 *   - `loop.index` / `loop.index0` / `loop.first` / `loop.last` inside for
 *   - special context variables: `messages` (array of the messages),
 *     `add_generation_prompt` (bool), `add_special_tokens` (bool)
 *
 * NOT supported (fails loudly with a runtime_error naming the construct):
 * macros, blocks, inheritance, function calls other than the listed filters,
 * arbitrary named filters (tojson, dictsort, ...), `namespace()`, `range`,
 * tests (`is`), and content-list messages.
 *
 * Output for lists / objects is rendered as JSON (strings as-is, booleans as
 * True/False, numbers decimally).
 *
 * @param tmpl  The template source.
 * @param messages  Messages; must be non-empty (llama.cpp renders empty context
 *                  only via explicit user opt — the server always passes >= 1).
 * @param add_generation_prompt  Exposed as the `add_generation_prompt` context var.
 * @param add_special_tokens     Exposed as the `add_special_tokens` context var.
 * @return The rendered prompt string.
 * @throws std::runtime_error  on a parse/eval/unsupported-construct failure.
 */
std::string render_chat_template(const std::string& tmpl,
                                 const std::vector<ChatTemplateMessage>& messages,
                                 bool add_generation_prompt = true,
                                 bool add_special_tokens = false);

} // namespace tekom
