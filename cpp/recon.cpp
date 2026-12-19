#include "recon.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mrirecon {

CentredFFT2D::CentredFFT2D(std::size_t n) : n_(n), reversed_(n, 0), twiddle_(n / 2) {
    if (n < 4 || (n & (n - 1)) != 0) throw std::invalid_argument("image size must be a power of two, at least 4");
    for (std::size_t i = 1, j = 0; i < n; ++i) {
        std::size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        reversed_[i] = j;
    }
    const double pi = std::acos(-1.0);
    for (std::size_t k = 0; k < n / 2; ++k) twiddle_[k] = std::polar(1.0, -2.0 * pi * double(k) / double(n));
}

// Transforms all columns of an n x width array at once. Each butterfly combines two whole
// rows, so memory is read in order and the inner loop can be vectorised.
void CentredFFT2D::fftColumns(cplx* a, std::size_t width, bool inverse) const {
    for (std::size_t i = 0; i < n_; ++i)
        if (i < reversed_[i]) std::swap_ranges(a + i * width, a + (i + 1) * width, a + reversed_[i] * width);
    for (std::size_t len = 2; len <= n_; len <<= 1) {
        const std::size_t half = len / 2, stride = n_ / len;
        for (std::size_t i = 0; i < n_; i += len)
            for (std::size_t k = 0; k < half; ++k) {
                const cplx w = twiddle_[k * stride];
                const double wr = w.real(), wi = inverse ? -w.imag() : w.imag();
                // std::complex<double> is guaranteed to be laid out as two doubles.
                double* top = reinterpret_cast<double*>(a + (i + k) * width);
                double* bottom = reinterpret_cast<double*>(a + (i + k + half) * width);
                for (std::size_t c = 0; c < 2 * width; c += 2) {
                    const double vr = bottom[c] * wr - bottom[c + 1] * wi;
                    const double vi = bottom[c] * wi + bottom[c + 1] * wr;
                    const double ur = top[c], ui = top[c + 1];
                    top[c] = ur + vr;
                    top[c + 1] = ui + vi;
                    bottom[c] = ur - vr;
                    bottom[c + 1] = ui - vi;
                }
            }
    }
}

// Transforms only the listed rows, as columns of a smaller array.
void CentredFFT2D::fftRows(cplx* data, const std::vector<std::size_t>& rows, bool inverse) const {
    const std::size_t width = rows.size();
    std::vector<cplx> packed(n_ * width);
    for (std::size_t j = 0; j < width; ++j)
        for (std::size_t c = 0; c < n_; ++c) packed[c * width + j] = data[rows[j] * n_ + c];
    fftColumns(packed.data(), width, inverse);
    for (std::size_t j = 0; j < width; ++j)
        for (std::size_t c = 0; c < n_; ++c) data[rows[j] * n_ + c] = packed[c * width + j];
}

// For n divisible by 4, an alternating sign before and after the FFT is the same
// as ifftshift before and fftshift after.
void CentredFFT2D::checkerboard(cplx* data) const {
    for (std::size_t r = 0; r < n_; ++r)
        for (std::size_t c = (r + 1) & 1; c < n_; c += 2) data[r * n_ + c] = -data[r * n_ + c];
}

void CentredFFT2D::forward(cplx* data, const std::vector<std::size_t>& rows) const {
    checkerboard(data);
    fftColumns(data, n_, false);
    fftRows(data, rows, false);
    finish(data);
}

void CentredFFT2D::inverse(cplx* data, const std::vector<std::size_t>& rows) const {
    checkerboard(data);
    fftRows(data, rows, true);
    fftColumns(data, n_, true);
    finish(data);
}

void CentredFFT2D::finish(cplx* data) const {
    checkerboard(data);
    const double scale = 1.0 / double(n_);
    for (std::size_t i = 0; i < n_ * n_; ++i) data[i] *= scale;
}

SenseOperator::SenseOperator(std::size_t n, std::size_t coils, const cplx* maps, const std::uint8_t* mask)
    : n_(n), coils_(coils), maps_(maps, maps + coils * n * n), mask_(mask, mask + n * n), fft_(n) {
    for (std::size_t r = 0; r < n; ++r)
        if (std::any_of(mask + r * n, mask + (r + 1) * n, [](std::uint8_t v) { return v != 0; })) sampledRows_.push_back(r);
}

void SenseOperator::forward(const Image& image, Image& data) const {
    const std::size_t pixels = imageSize();
    data.resize(dataSize());
    for (std::size_t c = 0; c < coils_; ++c) {
        cplx* out = data.data() + c * pixels;
        const cplx* map = maps_.data() + c * pixels;
        for (std::size_t i = 0; i < pixels; ++i) out[i] = map[i] * image[i];
        fft_.forward(out, sampledRows_);
        for (std::size_t i = 0; i < pixels; ++i)
            if (!mask_[i]) out[i] = 0.0;
    }
}

void SenseOperator::adjoint(const Image& data, Image& image) const {
    const std::size_t pixels = imageSize();
    image.assign(pixels, cplx(0.0));
    Image coil(pixels);
    for (std::size_t c = 0; c < coils_; ++c) {
        const cplx* in = data.data() + c * pixels;
        const cplx* map = maps_.data() + c * pixels;
        for (std::size_t i = 0; i < pixels; ++i) coil[i] = mask_[i] ? in[i] : cplx(0.0);
        fft_.inverse(coil.data(), sampledRows_);
        for (std::size_t i = 0; i < pixels; ++i) image[i] += std::conj(map[i]) * coil[i];
    }
}

HaarL1::HaarL1(std::size_t n, double lambda, int levels) : n_(n), lambda_(lambda), levels_(levels) {
    if (lambda < 0) throw std::invalid_argument("lambda must not be negative");
    if (levels < 1 || (n >> levels) < 1) throw std::invalid_argument("invalid number of wavelet levels");
}

void HaarL1::prox(Image& image, double step) {
    state_ = state_ * 1664525u + 1013904223u;
    const std::size_t sr = (state_ >> 8) % n_, sc = (state_ >> 20) % n_;
    Image w(n_ * n_), tmp(n_ * n_);
    for (std::size_t r = 0; r < n_; ++r)
        for (std::size_t c = 0; c < n_; ++c) w[r * n_ + c] = image[((r + sr) % n_) * n_ + (c + sc) % n_];

    for (int level = 0; level < levels_; ++level) {
        const std::size_t m = n_ >> level, h = m / 2;
        for (std::size_t r = 0; r < h; ++r)
            for (std::size_t c = 0; c < h; ++c) {
                const cplx a = w[2 * r * n_ + 2 * c], b = w[2 * r * n_ + 2 * c + 1];
                const cplx d = w[(2 * r + 1) * n_ + 2 * c], e = w[(2 * r + 1) * n_ + 2 * c + 1];
                tmp[r * n_ + c] = 0.5 * (a + b + d + e);
                tmp[r * n_ + c + h] = 0.5 * (a - b + d - e);
                tmp[(r + h) * n_ + c] = 0.5 * (a + b - d - e);
                tmp[(r + h) * n_ + c + h] = 0.5 * (a - b - d + e);
            }
        for (std::size_t r = 0; r < m; ++r) std::copy_n(&tmp[r * n_], m, &w[r * n_]);
    }

    const double threshold = lambda_ * step;
    const std::size_t coarse = n_ >> levels_;
    for (std::size_t r = 0; r < n_; ++r)
        for (std::size_t c = 0; c < n_; ++c) {
            if (r < coarse && c < coarse) continue;
            cplx& v = w[r * n_ + c];
            const double magnitude = std::abs(v);
            v = magnitude > threshold ? v * (1.0 - threshold / magnitude) : cplx(0.0);
        }

    for (int level = levels_ - 1; level >= 0; --level) {
        const std::size_t m = n_ >> level, h = m / 2;
        for (std::size_t r = 0; r < h; ++r)
            for (std::size_t c = 0; c < h; ++c) {
                const cplx a = w[r * n_ + c], b = w[r * n_ + c + h];
                const cplx d = w[(r + h) * n_ + c], e = w[(r + h) * n_ + c + h];
                tmp[2 * r * n_ + 2 * c] = 0.5 * (a + b + d + e);
                tmp[2 * r * n_ + 2 * c + 1] = 0.5 * (a - b + d - e);
                tmp[(2 * r + 1) * n_ + 2 * c] = 0.5 * (a + b - d - e);
                tmp[(2 * r + 1) * n_ + 2 * c + 1] = 0.5 * (a - b - d + e);
            }
        for (std::size_t r = 0; r < m; ++r) std::copy_n(&tmp[r * n_], m, &w[r * n_]);
    }
    for (std::size_t r = 0; r < n_; ++r)
        for (std::size_t c = 0; c < n_; ++c) image[((r + sr) % n_) * n_ + (c + sc) % n_] = w[r * n_ + c];
}

static double squaredNorm(const Image& x) {
    double sum = 0.0;
    for (const cplx& v : x) sum += std::norm(v);
    return sum;
}

Image conjugateGradient(const LinearOperator& op, const Image& data, int iterations, double l2) {
    Image x(op.imageSize(), cplx(0.0)), r, p, kspace, ap;
    op.adjoint(data, r);
    p = r;
    double rr = squaredNorm(r);
    const double stop = rr * 1e-20;
    for (int it = 0; it < iterations && rr > stop; ++it) {
        op.forward(p, kspace);
        op.adjoint(kspace, ap);
        double pap = 0.0;
        for (std::size_t i = 0; i < p.size(); ++i) {
            ap[i] += l2 * p[i];
            pap += (std::conj(p[i]) * ap[i]).real();
        }
        if (pap <= 0.0) break;
        const double alpha = rr / pap;
        for (std::size_t i = 0; i < p.size(); ++i) {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        const double next = squaredNorm(r), beta = next / rr;
        for (std::size_t i = 0; i < p.size(); ++i) p[i] = r[i] + beta * p[i];
        rr = next;
    }
    return x;
}

Image fista(const LinearOperator& op, const Image& data, Regulariser& reg, int iterations) {
    Image x, z, kspace, gradient;
    op.adjoint(data, x);
    z = x;
    double t = 1.0;
    for (int it = 0; it < iterations; ++it) {
        op.forward(z, kspace);
        for (std::size_t i = 0; i < kspace.size(); ++i) kspace[i] -= data[i];
        op.adjoint(kspace, gradient);
        Image next(z.size());
        for (std::size_t i = 0; i < z.size(); ++i) next[i] = z[i] - gradient[i];
        reg.prox(next, 1.0);
        const double tNext = 0.5 * (1.0 + std::sqrt(1.0 + 4.0 * t * t)), momentum = (t - 1.0) / tNext;
        for (std::size_t i = 0; i < z.size(); ++i) z[i] = next[i] + momentum * (next[i] - x[i]);
        x.swap(next);
        t = tNext;
    }
    return x;
}

}  // namespace mrirecon
