#pragma once
#include <string>

namespace tekom {

/**
 * @brief Split a detokenized generation into reasoning + visible content.
 *
 * Mirrors the upstream llama.cpp Inkling parser (common/parsers/inkling.cpp):
 * an assistant turn is a list of blocks, each closed by <|end_message|>:
 *
 *   <|message_model|><|content_thinking|>...<|end_message|>   -> reasoning
 *   <|message_model|><|content_text|>...<|end_message|>       -> content
 *
 * The marker strings are hardcoded for the Inkling family (same approach as
 * upstream's per-family parser). A stream containing NEITHER marker passes
 * through untouched (found_markers=false) so every other model's responses
 * are byte-identical to the pre-split behavior. An unterminated thinking
 * span (generation truncated by max_tokens) takes the rest of the stream as
 * reasoning. Structural tokens outside the two block kinds — headers, end
 * markers, and tool blocks (<|content_invoke_tool_json|>, which tekom's
 * server has no tool support for) — are dropped once markers are found.
 *
 * The split happens on the full detokenized text (the server streams
 * post-generation), so markers spanning chunk boundaries are not a concern.
 */
struct ReasoningSplit {
    std::string reasoning;         // concatenated thinking-block bodies
    std::string content;           // concatenated text-block bodies
    bool found_markers = false;    // false -> caller keeps the raw text as content
};

inline ReasoningSplit split_reasoning_content(const std::string& text) {
    static const std::string THINK = "<|content_thinking|>";
    static const std::string TEXT  = "<|content_text|>";
    static const std::string END   = "<|end_message|>";

    ReasoningSplit out;
    if (text.find(THINK) == std::string::npos && text.find(TEXT) == std::string::npos) {
        return out;  // not an Inkling-family stream — pass through untouched
    }
    out.found_markers = true;

    size_t scan = 0;
    while (true) {
        const size_t p_think = text.find(THINK, scan);
        const size_t p_text  = text.find(TEXT, scan);
        if (p_think == std::string::npos && p_text == std::string::npos) break;

        const bool is_think = p_think != std::string::npos &&
                              (p_text == std::string::npos || p_think < p_text);
        const size_t mpos = is_think ? p_think : p_text;
        const size_t mlen = is_think ? THINK.size() : TEXT.size();
        const size_t body_start = mpos + mlen;

        const size_t end = text.find(END, body_start);
        const std::string body = end == std::string::npos
                                     ? text.substr(body_start)  // truncated stream
                                     : text.substr(body_start, end - body_start);
        (is_think ? out.reasoning : out.content) += body;

        if (end == std::string::npos) break;  // nothing left to scan after this
        scan = end + END.size();
    }
    return out;
}

}  // namespace tekom