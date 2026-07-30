#include "mlx_engine/ir/ir.h"
#include "mlx_engine/ir/model_loader.h"
#include "mlx_engine/ir/safetensors_parser.h"
#include "mlx_engine/ir/gguf_parser.h"
#include "mlx_engine/ir/ir_executor.h"
#include "mlx_engine/backend/cpu_backend.h"
#include "mlx_engine/backend/cpu_allocator.h"
#include "mlx_engine/core/memory.h"
#include "mlx_engine/core/ops.h"
#include <iostream>
#include <fstream>
#include <vector>
#include <cstring>
#include <cassert>

using namespace mlx_engine;

void create_test_safetensors(const std::string& filepath) {
    std::vector<float> weights = {1.0f, 2.0f, 3.0f, 4.0f};
    std::string json_template = "{\"weight\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[PLACEHOLDER_START,PLACEHOLDER_END]}}";
    uint64_t header_len = json_template.size();
    uint64_t data_offset = 8 + header_len;
    uint64_t data_end = data_offset + weights.size() * sizeof(float);
    std::string json = json_template;
    size_t start_pos = json.find("PLACEHOLDER_START");
    size_t end_pos = json.find("PLACEHOLDER_END");
    json.replace(start_pos, std::to_string(data_offset).size(), std::to_string(data_offset));
    json.replace(end_pos, std::to_string(data_end).size(), std::to_string(data_end));

    std::ofstream file(filepath, std::ios::binary);
    file.write(reinterpret_cast<const char*>(&header_len), 8);
    file.write(json.c_str(), json.size());
    file.write(reinterpret_cast<const char*>(weights.data()), weights.size() * sizeof(float));
}

void create_test_gguf(const std::string& filepath) {
    std::ofstream file(filepath, std::ios::binary);
    uint32_t magic = 0x46554747;
    uint32_t version = 2;
    uint64_t tensor_count = 1, metadata_count = 0;
    file.write(reinterpret_cast<const char*>(&magic), 4);
    file.write(reinterpret_cast<const char*>(&version), 4);
    file.write(reinterpret_cast<const char*>(&tensor_count), 8);
    file.write(reinterpret_cast<const char*>(&metadata_count), 8);

    std::string name = "weight";
    uint64_t name_len = name.size();
    file.write(reinterpret_cast<const char*>(&name_len), 8);
    file.write(name.c_str(), name_len);

    uint32_t ndim = 2;
    file.write(reinterpret_cast<const char*>(&ndim), 4);
    int64_t dims[2] = {2, 2};
    file.write(reinterpret_cast<const char*>(dims), 16);

    uint32_t quant = 0; // F32
    file.write(reinterpret_cast<const char*>(&quant), 4);

    uint64_t offset = 4 + 4 + 8 + 8 + 8 + name_len + 4 + 16 + 4 + 8 + 8;
    uint64_t size = 16;
    file.write(reinterpret_cast<const char*>(&offset), 8);
    file.write(reinterpret_cast<const char*>(&size), 8);

    std::vector<float> weights = {1.0f, 2.0f, 3.0f, 4.0f};
    file.write(reinterpret_cast<const char*>(weights.data()), weights.size() * sizeof(float));
}

int main() {
    std::cout << "=== Phase 8 Demo: Model Loading & Execution ===" << std::endl;

    // Test 1: Safetensors parser
    std::cout << "\n--- Test 1: Safetensors Parser ---" << std::endl;
    create_test_safetensors("/tmp/test_model.safetensors");
    auto st_tensors = SafetensorsParser::list_tensors("/tmp/test_model.safetensors");
    assert(st_tensors.size() == 1);
    auto st_graph = SafetensorsParser::parse("/tmp/test_model.safetensors");
    std::cout << "Safetensors parser: PASS" << std::endl;

    // Test 2: GGUF parser
    std::cout << "\n--- Test 2: GGUF Parser ---" << std::endl;
    create_test_gguf("/tmp/test_model.gguf");
    auto gguf_tensors = GgufParser::list_tensors("/tmp/test_model.gguf");
    assert(gguf_tensors.size() == 1);
    auto gguf_graph = GgufParser::parse("/tmp/test_model.gguf");
    std::cout << "GGUF parser: PASS" << std::endl;

    // Test 3: ModelLoader
    std::cout << "\n--- Test 3: ModelLoader ---" << std::endl;
    auto loader_graph = ModelLoader::load("/tmp/test_model.safetensors", nullptr);
    assert(loader_graph->layers.size() == 1);
    std::cout << "ModelLoader: PASS" << std::endl;

    // Test 4: IRExecutor (WEIGHT, RELU, LINEAR) ---
    std::cout << "\n--- Test 4: IRExecutor (WEIGHT, RELU, LINEAR) ---" << std::endl;

    auto allocator = std::make_shared<CpuMemoryAllocator>();
    auto backend = std::make_shared<CpuBackend>();

    IRGraph mlp_graph;
    mlp_graph.name = "test_mlp";

    IRLayer input_layer;
    input_layer.name = "input";
    input_layer.op_type = IRLayer::OpType::IDENTITY;
    mlp_graph.layers.push_back(input_layer);
    mlp_graph.inputs.push_back("input");

    IRLayer w1_layer;
    w1_layer.name = "weight1";
    w1_layer.op_type = IRLayer::OpType::WEIGHT;
    w1_layer.output_names = {"weight1"};
    w1_layer.weight_data = {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    w1_layer.weight_shape = {4, 8};
    mlp_graph.layers.push_back(w1_layer);

    IRLayer w2_layer;
    w2_layer.name = "weight2";
    w2_layer.op_type = IRLayer::OpType::WEIGHT;
    w2_layer.output_names = {"weight2"};
    w2_layer.weight_data = {1.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 1.0f, 0.0f, 0.0f,
                            0.0f, 0.0f, 1.0f, 0.0f,
                            0.0f, 0.0f, 0.0f, 1.0f,
                            0.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 0.0f, 0.0f, 0.0f,
                            0.0f, 0.0f, 0.0f, 0.0f};
    w2_layer.weight_shape = {8, 4};
    mlp_graph.layers.push_back(w2_layer);

    IRLayer linear1_layer;
    linear1_layer.name = "linear1";
    linear1_layer.op_type = IRLayer::OpType::LINEAR;
    linear1_layer.input_names = {"input", "weight1"};
    linear1_layer.output_names = {"linear1_out"};
    mlp_graph.layers.push_back(linear1_layer);

    IRLayer relu_layer;
    relu_layer.name = "relu";
    relu_layer.op_type = IRLayer::OpType::RELU;
    relu_layer.input_names = {"linear1_out"};
    relu_layer.output_names = {"relu_out"};
    mlp_graph.layers.push_back(relu_layer);

    IRLayer linear2_layer;
    linear2_layer.name = "linear2";
    linear2_layer.op_type = IRLayer::OpType::LINEAR;
    linear2_layer.input_names = {"relu_out", "weight2"};
    linear2_layer.output_names = {"output"};
    mlp_graph.layers.push_back(linear2_layer);

    mlp_graph.outputs.push_back("output");

    IRExecutor executor(allocator, backend);
    std::vector<float> input_data = {1.0f, 2.0f, 3.0f, 4.0f};
    auto input_tensor = make_filled_tensor(0.0f, Shape{1, 4}, DType::FLOAT32, allocator, backend);
    std::memcpy(input_tensor.data_ptr(), input_data.data(), 4 * sizeof(float));
    executor.set_input("input", input_tensor);

    auto program = executor.compile(mlp_graph);
    program->sync();

    auto output = executor.get_output("output");
    auto* out_data = static_cast<float*>(output.data_ptr());

    std::cout << "Output: [";
    for (int i = 0; i < 4; ++i) {
        std::cout << out_data[i];
        if (i < 3) std::cout << ", ";
    }
    std::cout << "]" << std::endl;

    assert(out_data[0] == 1.0f);
    assert(out_data[1] == 2.0f);
    assert(out_data[2] == 3.0f);
    assert(out_data[3] == 4.0f);
    std::cout << "IRExecutor: PASS" << std::endl;

    std::cout << "\n=== All Phase 8 tests passed! ===" << std::endl;
    return 0;
}
