// _cuapriltags: Python binding for NVIDIA cuAprilTags (cuAprilTags.h, downloaded at
// build time, see CMakeLists.txt). Mirrors the C API:
//
//     nvCreateAprilTagsDetector  -> Detector(...)
//     cuAprilTagsDetect          -> Detector.detect(image)
//     cuAprilTagsDestroy         -> Detector.close()
//
// detect() validates the numpy image, copies it to the GPU (cuAprilTagsDetect only
// accepts GPU memory), runs the library and returns its fields unchanged as numpy arrays.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>  // intrinsics.cast<std::vector<float>>()

#include <cstdint>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

#include "cuAprilTags.h"

namespace py = pybind11;

namespace {

constexpr int kChannels = 3;  // RGB

// pybind11 turns std::runtime_error into RuntimeError and py::value_error into ValueError.

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::ostringstream msg;
        msg << what << " failed: " << cudaGetErrorName(err) << " (" << cudaGetErrorString(err) << ")";
        throw std::runtime_error(msg.str());
    }
}

// cuAprilTags returns 0 on success, otherwise an undocumented code.
void check_cuapriltags(int rc, const char* what) {
    if (rc != 0) {
        std::ostringstream msg;
        msg << what << " failed with code " << rc;
        throw std::runtime_error(msg.str());
    }
}

// Owns one cuAprilTags handle plus its stream, GPU image buffer and result array.
// Arguments are documented in docs/API.md.
class Detector {
public:
    Detector(int width, int height, int tile_size, int max_tags, py::object intrinsics, float tag_size)
        : width_(width), height_(height), max_tags_(max_tags) {
        // cuAprilTagsImageInput_t stores width/height as uint16_t, hence the 65535 limit.
        if (width <= 0 || height <= 0 || width > 65535 || height > 65535)
            throw py::value_error("width/height must be in [1, 65535]");
        if (tile_size <= 0) throw py::value_error("tile_size must be > 0");
        if (max_tags <= 0) throw py::value_error("max_tags must be > 0");
        if (!(tag_size > 0.0f)) throw py::value_error("tag_size must be > 0");  // also rejects NaN

        // Passing NULL intrinsics tells cuAprilTags to skip pose estimation.
        cuAprilTagsCameraIntrinsics_t cam{};
        const cuAprilTagsCameraIntrinsics_t* cam_ptr = nullptr;
        if (!intrinsics.is_none()) {
            auto values = intrinsics.cast<std::vector<float>>();
            if (values.size() != 4) throw py::value_error("intrinsics must be (fx, fy, cx, cy)");
            cam = {values[0], values[1], values[2], values[3]};
            cam_ptr = &cam;
            has_pose_ = true;
        }

        // The destructor does not run if the constructor throws, so clean up here.
        try {
            check_cuda(cudaStreamCreate(&stream_), "cudaStreamCreate");
            // Rows padded to dev_pitch_ bytes, as cuAprilTagsImageInput_t expects.
            check_cuda(cudaMallocPitch(reinterpret_cast<void**>(&dev_img_), &dev_pitch_,
                                       row_bytes(), static_cast<size_t>(height)),
                       "cudaMallocPitch");
            check_cuapriltags(nvCreateAprilTagsDetector(&handle_, width, height, tile_size, NVAT_TAG36H11,
                                                        cam_ptr, tag_size),
                              "nvCreateAprilTagsDetector");
        } catch (...) {
            release();
            throw;
        }
        tags_.resize(max_tags);
    }

    ~Detector() { release(); }

    // Safe to call twice.
    void close() {
        std::lock_guard<std::mutex> lock(mutex_);
        release();
    }

    bool closed() const { return handle_ == nullptr; }

    // Returns a dict named after the cuAprilTagsID_t fields: id (N,), hamming_error (N,),
    // corners (N, 4, 2), orientation (N, 9) and translation (N, 3), the last two None
    // without intrinsics.
    py::dict detect(py::array image) {
        validate_image(image);
        const uint32_t num_tags = run_on_gpu(image.data(), static_cast<size_t>(image.strides(0)));
        return pack_results(num_tags);
    }

    int width() const { return width_; }
    int height() const { return height_; }

private:
    size_t row_bytes() const { return static_cast<size_t>(width_) * kChannels; }

    // Accept only what can be copied straight to the GPU. Nothing is converted.
    void validate_image(const py::array& image) const {
        if (image.ndim() != 3 || image.shape(2) != kChannels)
            throw py::value_error("image must have shape (H, W, 3)");
        if (!image.dtype().is(py::dtype::of<uint8_t>()))
            throw py::value_error("image dtype must be uint8");
        if (image.shape(0) != height_ || image.shape(1) != width_) {
            std::ostringstream msg;
            msg << "image is " << image.shape(1) << "x" << image.shape(0) << " but detector was created for "
                << width_ << "x" << height_;
            throw py::value_error(msg.str());
        }
        // Rows must be packed RGB bytes but may be further apart than width * 3 bytes
        // (e.g. a crop of a wider image): cudaMemcpy2DAsync takes the row stride.
        if (image.strides(2) != 1 || image.strides(1) != kChannels ||
            image.strides(0) < static_cast<py::ssize_t>(row_bytes()))
            throw py::value_error(
                "image rows must be packed RGB bytes with a positive row stride (use np.ascontiguousarray)");
    }

    // Upload, detect and wait. Returns the number of tags written to tags_.
    uint32_t run_on_gpu(const void* src, size_t src_pitch) {
        uint32_t num_tags = 0;

        // Let other Python threads run while the GPU works (no Python objects touched
        // below, the caller keeps the array alive). Calls on one detector take turns.
        py::gil_scoped_release no_gil;
        std::lock_guard<std::mutex> lock(mutex_);
        if (!handle_) throw std::runtime_error("detector is closed");

        check_cuda(cudaMemcpy2DAsync(dev_img_, dev_pitch_, src, src_pitch, row_bytes(), height_,
                                     cudaMemcpyHostToDevice, stream_),
                   "cudaMemcpy2DAsync");

        cuAprilTagsImageInput_t input{};
        input.dev_ptr = reinterpret_cast<uchar3*>(dev_img_);
        input.pitch = dev_pitch_;
        input.width = static_cast<uint16_t>(width_);
        input.height = static_cast<uint16_t>(height_);
        check_cuapriltags(cuAprilTagsDetect(handle_, &input, tags_.data(), &num_tags, max_tags_, stream_),
                          "cuAprilTagsDetect");
        check_cuda(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");

        // The library already caps this, but it is checked anyway because it is used as an index.
        if (num_tags > static_cast<uint32_t>(max_tags_)) num_tags = static_cast<uint32_t>(max_tags_);
        return num_tags;
    }

    // Copy the first num_tags results into new numpy arrays (needs the GIL).
    py::dict pack_results(uint32_t num_tags) const {
        const py::ssize_t n = num_tags;
        py::array_t<int32_t> id(n), hamming_error(n);
        py::array_t<float> corners({n, py::ssize_t(4), py::ssize_t(2)});
        py::array_t<float> orientation({has_pose_ ? n : 0, py::ssize_t(9)});
        py::array_t<float> translation({has_pose_ ? n : 0, py::ssize_t(3)});
        auto id_v = id.mutable_unchecked<1>();
        auto ham_v = hamming_error.mutable_unchecked<1>();
        auto cor_v = corners.mutable_unchecked<3>();
        auto ori_v = orientation.mutable_unchecked<2>();
        auto tra_v = translation.mutable_unchecked<2>();
        for (py::ssize_t i = 0; i < n; ++i) {
            const cuAprilTagsID_t& tag = tags_[i];
            id_v(i) = tag.id;
            ham_v(i) = tag.hamming_error;
            for (int k = 0; k < 4; ++k) {
                cor_v(i, k, 0) = tag.corners[k].x;
                cor_v(i, k, 1) = tag.corners[k].y;
            }
            if (has_pose_) {
                // 3x3 rotation stored column-major, returned as the library gives it.
                for (int k = 0; k < 9; ++k) ori_v(i, k) = tag.orientation[k];
                for (int k = 0; k < 3; ++k) tra_v(i, k) = tag.translation[k];
            }
        }
        py::dict out;
        out["id"] = id;
        out["hamming_error"] = hamming_error;
        out["corners"] = corners;
        // Without intrinsics the library computes no pose, so return None, not leftovers.
        out["orientation"] = has_pose_ ? py::object(orientation) : py::none();
        out["translation"] = has_pose_ ? py::object(translation) : py::none();
        return out;
    }

    // Callers hold mutex_ (or are the destructor / failed constructor).
    void release() {
        if (handle_) {
            cuAprilTagsDestroy(handle_);
            handle_ = nullptr;
        }
        if (dev_img_) {
            cudaFree(dev_img_);
            dev_img_ = nullptr;
        }
        if (stream_) {
            cudaStreamDestroy(stream_);
            stream_ = nullptr;
        }
    }

    int width_, height_, max_tags_;
    bool has_pose_ = false;

    cuAprilTagsHandle handle_ = nullptr;  // nullptr means closed
    cudaStream_t stream_ = nullptr;
    uint8_t* dev_img_ = nullptr;          // RGB image on the GPU
    size_t dev_pitch_ = 0;                // bytes between rows of dev_img_
    std::vector<cuAprilTagsID_t> tags_;   // results, size max_tags_
    std::mutex mutex_;                    // serializes detect() and close()
};

}  // namespace

PYBIND11_MODULE(_cuapriltags, m) {
    m.doc() = "Binding for NVIDIA cuAprilTags (tag36h11). Use the cuapriltags package instead.";

    py::class_<Detector>(m, "Detector")
        .def(py::init<int, int, int, int, py::object, float>(), py::arg("width"), py::arg("height"),
             py::arg("tile_size") = 4, py::arg("max_tags") = 64, py::arg("intrinsics") = py::none(),
             py::arg("tag_size") = 1.0f)
        .def("detect", &Detector::detect, py::arg("image"))
        .def("close", &Detector::close)
        .def_property_readonly("closed", &Detector::closed)
        .def_property_readonly("width", &Detector::width)
        .def_property_readonly("height", &Detector::height);
}
