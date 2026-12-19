// Iterative parallel-imaging reconstruction for 2D Cartesian MRI.
#pragma once
#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mrirecon {

using cplx = std::complex<double>;
using Image = std::vector<cplx>;

// Centred, orthonormal 2D FFT on an n x n grid. n must be a power of two and at least 4.
// `rows` lists the k-space rows that hold samples. The others are skipped: forward() leaves
// them unfinished, so the caller must discard them, and inverse() expects them to be zero.
class CentredFFT2D {
public:
    explicit CentredFFT2D(std::size_t n);
    void forward(cplx* data, const std::vector<std::size_t>& rows) const;
    void inverse(cplx* data, const std::vector<std::size_t>& rows) const;

private:
    void fftColumns(cplx* data, std::size_t width, bool inverse) const;
    void fftRows(cplx* data, const std::vector<std::size_t>& rows, bool inverse) const;
    void checkerboard(cplx* data) const;
    void finish(cplx* data) const;
    std::size_t n_;
    std::vector<std::size_t> reversed_;
    std::vector<cplx> twiddle_;
};

// Interface for a linear forward model A and its adjoint A^H.
class LinearOperator {
public:
    virtual ~LinearOperator() = default;
    virtual std::size_t imageSize() const = 0;
    virtual std::size_t dataSize() const = 0;
    virtual void forward(const Image& image, Image& data) const = 0;
    virtual void adjoint(const Image& data, Image& image) const = 0;
};

// SENSE model: coil sensitivities, then FFT, then the k-space sampling mask.
class SenseOperator final : public LinearOperator {
public:
    SenseOperator(std::size_t n, std::size_t coils, const cplx* maps, const std::uint8_t* mask);
    std::size_t imageSize() const override { return n_ * n_; }
    std::size_t dataSize() const override { return coils_ * n_ * n_; }
    void forward(const Image& image, Image& data) const override;
    void adjoint(const Image& data, Image& image) const override;

private:
    std::size_t n_, coils_;
    std::vector<cplx> maps_;
    std::vector<std::uint8_t> mask_;
    std::vector<std::size_t> sampledRows_;
    CentredFFT2D fft_;
};

// Interface for the proximal step of a regulariser.
class Regulariser {
public:
    virtual ~Regulariser() = default;
    virtual void prox(Image& image, double step) = 0;
};

// L1 penalty on orthonormal Haar detail coefficients, with a different circular
// shift at each call (cycle spinning) to reduce block artefacts.
class HaarL1 final : public Regulariser {
public:
    HaarL1(std::size_t n, double lambda, int levels);
    void prox(Image& image, double step) override;

private:
    std::size_t n_;
    double lambda_;
    int levels_;
    std::uint32_t state_ = 12345;
};

// Solves (A^H A + l2 I) x = A^H y by conjugate gradients.
Image conjugateGradient(const LinearOperator& op, const Image& data, int iterations, double l2);

// Minimises 0.5 ||Ax - y||^2 + R(x) by FISTA. Assumes ||A|| <= 1, so the step size is 1.
Image fista(const LinearOperator& op, const Image& data, Regulariser& reg, int iterations);

}  // namespace mrirecon
