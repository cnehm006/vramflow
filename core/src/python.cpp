#include "vramflow/block_store.hpp"

#include <pybind11/pybind11.h>

#include <cstdint>

namespace py = pybind11;

namespace {
using namespace vramflow;

// Keep the tensor alive and hold the GIL through the blocking call. The
// pointer never becomes part of a Python block handle or the store's state.
struct Buffer {
    std::span<std::byte> data;
    cudaStream_t stream;
};

Buffer buffer(const py::object& tensor, bool writable) {
    const auto torch = py::module_::import("torch");
    if (py::type::of(tensor).ptr() != torch.attr("Tensor").ptr())
        throw py::type_error("expected a plain torch.Tensor");
    if (!tensor.attr("is_cuda").cast<bool>() || tensor.attr("is_nested").cast<bool>() ||
        tensor.attr("layout").ptr() != torch.attr("strided").ptr() ||
        !tensor.attr("is_contiguous")().cast<bool>() || tensor.attr("is_conj")().cast<bool>() ||
        tensor.attr("is_neg")().cast<bool>())
        throw py::value_error("expected a contiguous CUDA tensor with resolved values");
    if (writable && (tensor.attr("requires_grad").cast<bool>() ||
                     (tensor.attr("is_inference")().cast<bool>() &&
                      !torch.attr("is_inference_mode_enabled")().cast<bool>())))
        throw py::value_error("load requires a writable inference buffer");

    // A view can outlive a resize of the underlying storage.
    const auto bytes = tensor.attr("nbytes").cast<std::size_t>();
    const auto capacity = tensor.attr("untyped_storage")().attr("nbytes")().cast<std::size_t>();
    const auto offset = tensor.attr("storage_offset")().cast<std::size_t>();
    const auto width = tensor.attr("element_size")().cast<std::size_t>();
    if (!bytes || !width || bytes > capacity || offset > (capacity - bytes) / width)
        throw py::value_error("empty or truncated tensor storage");

    const auto stream = torch.attr("cuda").attr("current_stream")(tensor.attr("device"));
    const auto pointer = torch.attr("Tensor").attr("data_ptr")(tensor).cast<std::uintptr_t>();
    return {{reinterpret_cast<std::byte*>(pointer), bytes},
            reinterpret_cast<cudaStream_t>(stream.attr("cuda_stream").cast<std::uintptr_t>())};
}
} // namespace

PYBIND11_MODULE(_vramflow, module) {
    py::class_<BlockId>(module, "BlockId");
    py::class_<BlockStore>(module, "HostPool", "Fixed-size pinned blocks on the current CUDA device.")
        .def(py::init([](std::size_t block_bytes, std::size_t slots) {
            return std::make_unique<BlockStore>(block_bytes, slots, 0);
        }), py::arg("block_bytes"), py::arg("slots"))
        .def("put", [](BlockStore& store, const py::object& tensor) {
            const auto src = buffer(tensor, false);
            return store.put_from_device(src.data, src.stream);
        }, py::arg("tensor"))
        .def("load", [](BlockStore& store, BlockId id, const py::object& tensor) {
            const auto dst = buffer(tensor, true);
            store.load_to_device(id, dst.data, dst.stream);
            // Direct CUDA writes bypass PyTorch's in-place operation tracking.
            py::module_::import("torch.autograd.graph").attr("increment_version")(tensor);
        }, py::arg("id"), py::arg("tensor"))
        .def("release", &BlockStore::release, py::arg("id"))
        .def("close", &BlockStore::close);
}
