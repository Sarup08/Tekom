#pragma once
#include <iostream>
#include <cstdio>
#include <cstdarg>
#include <string>

namespace mlx_engine {

enum class LogLevel : int {
    OFF   = 0,
    ERROR = 1,
    WARN  = 2,
    INFO  = 3,
    DEBUG = 4
};

inline LogLevel& g_log_level() {
    static LogLevel level = LogLevel::INFO;
    return level;
}

inline const char* log_level_name(LogLevel lvl) {
    switch (lvl) {
        case LogLevel::OFF:   return "OFF";
        case LogLevel::ERROR: return "ERROR";
        case LogLevel::WARN:  return "WARN";
        case LogLevel::INFO:  return "INFO";
        case LogLevel::DEBUG: return "DEBUG";
    }
    return "???";
}

inline LogLevel log_level_from_str(const char* s) {
    if (!s) return LogLevel::INFO;
    if (std::strcmp(s, "off") == 0 || std::strcmp(s, "0") == 0) return LogLevel::OFF;
    if (std::strcmp(s, "error") == 0 || std::strcmp(s, "1") == 0) return LogLevel::ERROR;
    if (std::strcmp(s, "warn") == 0 || std::strcmp(s, "2") == 0) return LogLevel::WARN;
    if (std::strcmp(s, "info") == 0 || std::strcmp(s, "3") == 0) return LogLevel::INFO;
    if (std::strcmp(s, "debug") == 0 || std::strcmp(s, "4") == 0) return LogLevel::DEBUG;
    return LogLevel::INFO;
}

inline void log_emit(LogLevel level, const char* fmt, ...) {
    if (static_cast<int>(level) > static_cast<int>(g_log_level())) return;
    std::fprintf(stderr, "[%s] ", log_level_name(level));
    va_list args;
    va_start(args, fmt);
    std::vfprintf(stderr, fmt, args);
    va_end(args);
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
}

} // namespace mlx_engine

#define LOG_ERROR(...) mlx_engine::log_emit(mlx_engine::LogLevel::ERROR, __VA_ARGS__)
#define LOG_WARN(...)  mlx_engine::log_emit(mlx_engine::LogLevel::WARN,  __VA_ARGS__)
#define LOG_INFO(...)  mlx_engine::log_emit(mlx_engine::LogLevel::INFO,  __VA_ARGS__)
#define LOG_DEBUG(...) mlx_engine::log_emit(mlx_engine::LogLevel::DEBUG, __VA_ARGS__)
