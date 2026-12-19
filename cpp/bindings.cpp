#include <pybind11/complex.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "recon.hpp"

namespace py = pybind11;
using namespace mrirecon;
using ComplexArray = py::array_t<cplx, py::array::c_style | py::array::forcecast>;
using MaskArray = py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast>;

static SenseOperator makeOperator(const ComplexArray& data, const ComplexArray& maps, const MaskArray& mask) {
    if (data.ndim() != 3 || data.shape(1) != data.shape(2)) throw std::invalid_argument("kspace must have shape (coils, n, n)");
    if (maps.ndim() != 3 || !std::equal(maps.shape(), maps.shape() + 3, data.shape()))
        throw std::invalid_argument("maps must have the same shape as kspace");
    if (mask.ndim() != 2 || mask.shape(0) != data.shape(1) || mask.shape(1) != data.shape(2))
        throw std::invalid_argument("mask must have shape (n, n)");
    return SenseOperator(data.shape(1), data.shape(0), maps.data(), mask.data());
}

static ComplexArray toArray(const Image& image, py::ssize_t n) {
    ComplexArray out({n, n});
    std::copy(image.begin(), image.end(), out.mutable_data());
    return out;
}

template <class Solve>
static ComplexArray run(const ComplexArray& kspace, const ComplexArray& maps, const MaskArray& mask, Solve solve) {
    const SenseOperator op = makeOperator(kspace, maps, mask);
    const Image data(kspace.data(), kspace.data() + kspace.size());
    Image result;
    {
        py::gil_scoped_release release;
        result = solve(op, data);
    }
    return toArray(result, kspace.shape(1));
}

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ solvers for Cartesian parallel MRI";
    m.def("adjoint", [](const ComplexArray& k, const ComplexArray& s, const MaskArray& mask) {
        return run(k, s, mask, [](const SenseOperator& op, const Image& y) { Image x; op.adjoint(y, x); return x; });
    }, py::arg("kspace"), py::arg("maps"), py::arg("mask"));
    m.def("cg_sense", [](const ComplexArray& k, const ComplexArray& s, const MaskArray& mask, int iterations, double l2) {
        return run(k, s, mask, [=](const SenseOperator& op, const Image& y) { return conjugateGradient(op, y, iterations, l2); });
    }, py::arg("kspace"), py::arg("maps"), py::arg("mask"), py::arg("iterations") = 20, py::arg("l2") = 1e-3);
    m.def("fista_wavelet", [](const ComplexArray& k, const ComplexArray& s, const MaskArray& mask, int iterations, double lambda, int levels) {
        return run(k, s, mask, [=](const SenseOperator& op, const Image& y) {
            HaarL1 reg(static_cast<std::size_t>(std::sqrt(double(op.imageSize())) + 0.5), lambda, levels);
            return fista(op, y, reg, iterations);
        });
    }, py::arg("kspace"), py::arg("maps"), py::arg("mask"), py::arg("iterations") = 60, py::arg("lam") = 2e-3, py::arg("levels") = 4);
}
