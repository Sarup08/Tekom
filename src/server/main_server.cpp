#include "tekom/server/server.h"
#include "tekom/core/log.h"
#include <iostream>
#include <cstring>
#include <csignal>
#include <cstdlib>
#include <sstream>
#include <getopt.h>

using namespace tekom;

static llama_server* g_server = nullptr;

// getopt_long discriminants for the long-only options. Multi-character char
// literals (e.g. 'Lk') are implementation-defined and warn under -Wmultichar;
// distinct integers are portable and unambiguous.
enum {
    OPT_MLOCK = 256,
    OPT_THREADS_HTTP,
    OPT_TEMP,
    OPT_TOP_P,
    OPT_MIN_P,
    OPT_REPEAT_PEN,
    OPT_TURBO_QUANT,
    OPT_ZERO_COPY,
    OPT_DRAFT_MODEL,
    OPT_KV_STORAGE,
};

void sigint_handler(int /*sig*/) {
    LOG_ERROR("\nReceived SIGINT — shutting down...");
    if (g_server) {
        g_server->stop();
    }
}

void print_usage(const char* prog) {
    std::cout << "Usage: " << prog << " [options]\n"
              << "\n"
              << "Model & Path:\n"
              << "  -m, --model <path>        Path to GGUF/Safetensors model file\n"
              << "      --model-alias <name>  Display name for the model in API responses\n"
              << "      --lora <path>         Apply LoRA adapter(s) to the model\n"
              << "      --lora-scaled <p,s>   Apply scaled LoRA adapters (path,scale)\n"
              << "      --draft-model <path>  DFlash2 block-diffusion drafter GGUF (inkling2 target;\n"
              << "                            two-model speculative decoding — output-identical, faster)\n"
              << "\n"
              << "Hardware, Context & Memory:\n"
              << "  -c, --ctx-size <n>        Text context size in tokens (default: 4096)\n"
              << "  -g, --n-gpu-layers <n>    Not yet consumed — selection is all-or-nothing;\n"
              << "                            use TEKOM_BACKEND=cpu|metal|cuda (default: 0)\n"
              << "  -b, --batch-size <n>      Logical batch size for prompt processing (default: 512)\n"
              << "  -U, --ubatch-size <n>     Physical micro-batch size (default: 512)\n"
              << "  -t, --threads <n>         Number of CPU threads (default: 4)\n"
              << "  -T, --threads-batch <n>   CPU threads for batch processing (default: 4)\n"
              << "  -f, --flash-attn          Enable FlashAttention optimization\n"
              << "      --kv-cache-type <t>   KV cache type: f32, f16, bf16, q8_0, q4_0, q5_0, q4_1, q5_1, turbo, nvfp4 (default: f32)\n"
              << "                            'turbo' = TurboQuant codebook KV (~3 bits/elem; needs power-of-two head_dim)\n"
              << "                            'nvfp4' = NVFP4 compressed KV (4.5 bits/elem; head_dim a multiple of 16)\n"
              << "      --turbo-quant <t>     KV quant used during prefill: bf16, fp16, f16, int8, int4 (default: f32 = full precision)\n"
              << "      --no-mmap             Do not memory-map model file\n"
              << "      --zero-copy          Borrow raw weights from a live mmap (no host copy; opt-in).\n"
              << "                            Env var TEKOM_ZERO_COPY_WEIGHTS=1 also enables it.\n"
              << "      --kv-storage <loc>   KV pool storage (default: file-backed mmap in $TMPDIR — the\n"
              << "                            SSD tier; ADR 0020). <loc> = a directory, \"file\" = $TMPDIR,\n"
              << "                            \"ram\" = in-RAM pools (no tiering). Env TEKOM_KV_STORAGE also.\n"
              << "      --mlock               Lock model in RAM, preventing OS swapping\n"
              << "\n"
              << "Server Network & Security:\n"
              << "  --host <ip>               IP address to listen on (default: 127.0.0.1)\n"
              << "  -p, --port <port>         Port number to listen on (default: 8080)\n"
              << "      --api-key <key>       Require Authorization Bearer token\n"
              << "      --path <dir>          Serve static web files from custom directory\n"
              << "      --timeout <s>         Request timeout in seconds (default: 300)\n"
              << "      --threads-http <n>    Background worker threads for HTTP (default: 4)\n"
              << "  -P, --parallel <n>        Concurrent request slots (default: 4)\n"
              << "\n"
              << "Sampling & Generation Defaults:\n"
              << "      --temp <f>            Default sampling temperature (default: 0.8)\n"
              << "      --top-k <n>           Default top-k sampling (default: 40)\n"
              << "      --top-p <f>           Default top-p sampling (default: 0.95)\n"
              << "      --min-p <f>           Default min-p sampling (default: 0.05)\n"
              << "      --repeat-penalty <f>  Default repetition penalty (default: 1.1)\n"
              << "\n"
              << "Logging:\n"
              << "      --log-level <level>   Log level: off(0), error(1), warn(2), info(3), debug(4) (default: 3)\n"
              << "  -v, --verbose             Shorthand for --log-level=debug\n"
              << "  -h, --help                Show this help message\n"
              << "\n"
              << "Endpoints:\n"
              << "  POST /                    Web UI chat interface\n"
              << "  POST /v1/chat/completions OpenAI-compatible chat completions (SSE streaming)\n"
              << "  POST /v1/completions      OpenAI-compatible text completions\n"
              << "  GET  /v1/models           List available models\n"
              << "  POST /v1/messages         Anthropic-compatible messages API\n"
              << "  GET  /health              Health check\n"
              << "\n"
              << "Examples:\n"
              << "  " << prog << " -m models/llama-3-8b.gguf --ctx-size 16384 --flash-attn\n"
              << "  " << prog << " -m models/mistral-7b.gguf -ngl 33 --kv-cache-type q8_0 --port 9000\n"
              << "  " << prog << " -m models/llama-3-8b.gguf --turbo-quant int8 --port 9000\n"
              << "  " << prog << " --host 0.0.0.0 --port 8080 --parallel 8 --threads 8\n"
              << "  " << prog << " -m model.gguf --lora adapter.gguf --temp 0.7 --top-p 0.9\n"
              << "  " << prog << " -m model.gguf --log-level debug\n"
              << std::endl;
}

// Parse a numeric CLI option; garbage ("-t abc", "--temp 0.7x") is a usage
// error (clean message + exit 1), not an uncaught std::invalid_argument
// crash. Trailing junk is rejected too: the stream must be fully consumed.
template <typename T>
T parse_num(const char* s, const char* opt) {
    std::istringstream iss(s);
    T v{};
    if (!(iss >> v) || !iss.eof()) {
        std::cerr << "Error: invalid value for " << opt << ": '" << s << "'\n";
        std::exit(1);
    }
    return v;
}

int main(int argc, char* argv[]) {
    llama_server::server_config config;
    std::string turbo_quant_arg;
    bool have_turbo_quant = false;
    bool ngl_given = false;
    bool have_kv_cache_type = false;

    static struct option long_options[] = {
        {"model",              required_argument, 0, 'm'},
        {"model-alias",        required_argument, 0, 'M'},
        {"lora",               required_argument, 0, 'L'},
        {"lora-scaled",        required_argument, 0, 'S'},
        {"host",               required_argument, 0, 'H'},
        {"port",               required_argument, 0, 'p'},
        {"ctx-size",           required_argument, 0, 'c'},
        {"n-gpu-layers",       required_argument, 0, 'g'},
        {"batch-size",         required_argument, 0, 'B'},
        {"ubatch-size",        required_argument, 0, 'U'},
        {"threads",            required_argument, 0, 't'},
        {"threads-batch",      required_argument, 0, 'T'},
        {"flash-attn",         no_argument,       0, 'f'},
        {"kv-cache-type",      required_argument, 0, 'k'},
        {"turbo-quant",        required_argument, 0, OPT_TURBO_QUANT},
        {"no-mmap",            no_argument,       0, 'N'},
        {"zero-copy",           no_argument,       0, OPT_ZERO_COPY},
        {"kv-storage",         required_argument, 0, OPT_KV_STORAGE},
        {"draft-model",        required_argument, 0, OPT_DRAFT_MODEL},
        {"mlock",              no_argument,       0, OPT_MLOCK},
        {"api-key",            required_argument, 0, 'A'},
        {"path",               required_argument, 0, 'W'},
        {"timeout",            required_argument, 0, 'O'},
        {"threads-http",       required_argument, 0, OPT_THREADS_HTTP},
        {"parallel",           required_argument, 0, 'P'},
        {"temp",               required_argument, 0, OPT_TEMP},
        {"top-k",              required_argument, 0, 'K'},
        {"top-p",              required_argument, 0, OPT_TOP_P},
        {"min-p",              required_argument, 0, OPT_MIN_P},
        {"repeat-penalty",     required_argument, 0, OPT_REPEAT_PEN},
        {"log-level",          required_argument, 0, 'l'},
        {"verbose",            no_argument,       0, 'v'},
        {"help",               no_argument,       0, 'h'},
        {0, 0, 0, 0}
    };

    int opt;
    while ((opt = getopt_long(argc, argv, "m:H:p:c:g:B:U:t:T:fk:Nvhp:P:K:l:", long_options, nullptr)) != -1) {
        switch (opt) {
            case 'm':
                config.model_path = optarg;
                break;
            case 'M':
                config.model_alias = optarg;
                break;
            case 'L':
                config.lora_path = optarg;
                break;
            case 'S': {
                // Parse path,scale format
                std::string arg(optarg);
                auto comma = arg.find(',');
                if (comma != std::string::npos) {
                    std::string path = arg.substr(0, comma);
                    float scale = 1.0f;
                    try { scale = std::stof(arg.substr(comma + 1)); } catch (...) { scale = 1.0f; }
                    config.lora_scales[path] = scale;
                }
                break;
            }
            case 'H':
                config.host = optarg;
                break;
            case 'p':
                config.port = parse_num<int>(optarg, "--port");
                break;
            case 'c':
                config.ctx_size = parse_num<int>(optarg, "--ctx-size");
                break;
            case 'g':
                config.n_gpu_layers = parse_num<int>(optarg, "--n-gpu-layers");
                ngl_given = true;
                break;
            case 'B':
                config.batch_size = parse_num<int>(optarg, "--batch-size");
                break;
            case 'U':
                config.ubatch_size = parse_num<int>(optarg, "--ubatch-size");
                break;
            case 't':
                config.n_threads = parse_num<int>(optarg, "--threads");
                break;
            case 'T':
                config.n_threads_batch = parse_num<int>(optarg, "--threads-batch");
                break;
            case 'f':
                config.flash_attn = true;
                break;
            case 'k':
                config.kv_cache_type = optarg;
                have_kv_cache_type = true;
                break;
            case OPT_TURBO_QUANT:
                turbo_quant_arg = optarg;
                have_turbo_quant = true;
                break;
            case 'N':
                config.no_mmap = true;
                break;
            case OPT_ZERO_COPY:
                config.zero_copy = true;
                break;
            case OPT_KV_STORAGE:
                // The KV view reads TEKOM_KV_STORAGE at construction (ADR 0020);
                // the flag is sugar over the env var — set it before any context
                // exists. Invalid directories fail loudly at context construction.
                setenv("TEKOM_KV_STORAGE", optarg, 1);
                break;
            case OPT_DRAFT_MODEL:
                config.draft_model_path = optarg;
                break;
            case OPT_MLOCK:
                config.mlock = true;
                break;
            case 'A':
                config.api_key = optarg;
                break;
            case 'W':
                config.web_root = optarg;
                break;
            case 'O':
                config.timeout_seconds = parse_num<int>(optarg, "--timeout");
                break;
            case OPT_THREADS_HTTP:
                config.n_http_threads = parse_num<int>(optarg, "--threads-http");
                break;
            case 'P':
                config.parallel = parse_num<int>(optarg, "--parallel");
                break;
            case OPT_TEMP:
                config.temperature = parse_num<float>(optarg, "--temp");
                break;
            case 'K':
                config.top_k = parse_num<int>(optarg, "--top-k");
                break;
            case OPT_TOP_P:
                config.top_p = parse_num<float>(optarg, "--top-p");
                break;
            case OPT_MIN_P:
                config.min_p = parse_num<float>(optarg, "--min-p");
                break;
            case OPT_REPEAT_PEN:
                config.repeat_penalty = parse_num<float>(optarg, "--repeat-penalty");
                break;
            case 'l':
                g_log_level() = log_level_from_str(optarg);
                break;
            case 'v':
                g_log_level() = LogLevel::DEBUG;
                break;
            case 'h':
                print_usage(argv[0]);
                return 0;
            default:
                print_usage(argv[0]);
                return 1;
        }
    }

    // --n-gpu-layers is parsed and carried but never consumed: backend selection is
    // all-or-nothing (best_backend()). Warn loudly rather than let the flag
    // imply per-layer offload that does not happen.
    if (ngl_given) {
        LOG_WARN("--n-gpu-layers is parsed but not yet consumed: backend "
                 "selection is all-or-nothing. Use TEKOM_BACKEND=cpu|metal|cuda "
                 "to choose the backend.");
    }

    // --turbo-quant is the friendly front-end for the prefill KV quant (D3):
    // it maps onto the same KV cache type as --kv-cache-type. f32 (the no-flag
    // default) keeps prefill bit-identical to the historical FP32 path; the
    // other options put the quantization error in the prefill math.
    if (have_turbo_quant && have_kv_cache_type) {
        std::cerr << "Error: use only one of --turbo-quant or --kv-cache-type\n";
        return 1;
    }
    if (have_turbo_quant) {
        try {
            config.kv_cache_type = turbo_quant_to_kv_cache_type(turbo_quant_arg);
        } catch (const std::exception& e) {
            std::cerr << "Error: " << e.what() << "\n";
            return 1;
        }
    }

    // Install SIGINT handler
    std::signal(SIGINT, sigint_handler);

    LOG_INFO("╔══════════════════════════════════════════════════════════╗");
    LOG_INFO("║                   tekom Server v0.1.0                   ║");
    LOG_INFO("║  OpenAI & Anthropic Compatible API Server               ║");
    LOG_INFO("╚══════════════════════════════════════════════════════════╝");
    LOG_INFO("Log level: %s", log_level_name(g_log_level()));

    g_server = new llama_server(config);
    try {
        g_server->start();
    } catch (const std::exception& e) {
        // Model load or executor init failed (A2): report the cause and exit
        // non-zero instead of aborting on an unhandled exception or silently
        // serving placeholder logits.
        LOG_ERROR("Server failed to start: %s", e.what());
        delete g_server;
        g_server = nullptr;
        return 1;
    }

    delete g_server;
    g_server = nullptr;

    return 0;
}
