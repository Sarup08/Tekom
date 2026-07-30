#pragma once
#include <string>

namespace mlx_engine {

/**
 * @brief Embedded Web UI for the AIEF server.
 *
 * Provides a modern, responsive chat interface served at the root route (GET /).
 * Uses Tailwind CSS (via CDN) for styling and vanilla JavaScript for chat functionality.
 */
class WebUI {
public:
    /**
     * @brief Get the embedded HTML content.
     */
    static std::string get_html();

    /**
     * @brief Get the content type for the response.
     */
    static std::string content_type() {
        return "text/html; charset=utf-8";
    }
};

} // namespace mlx_engine
