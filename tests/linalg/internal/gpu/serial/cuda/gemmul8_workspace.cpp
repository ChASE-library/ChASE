// This file is a part of ChASE.
// Copyright (c) 2015-2026, Simulation and Data Laboratory Quantum Materials,
//   Forschungszentrum Juelich GmbH, Germany. All rights reserved.
// License is 3-clause BSD:
// https://github.com/ChASE-library/ChASE

// gemmul8Tgemm must not report success when it did not compute C. GEMMul8
// treats a null workspace as a size query and returns without a product.

#include <gtest/gtest.h>

#if defined(CHASE_OZAKI_GEMMUL8)

#include "external/gemmul8pp/gemmul8pp.hpp"
#include <cmath>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <vector>

class Gemmul8WorkspaceGPUTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ASSERT_EQ(cublasCreate(&handle_), CUBLAS_STATUS_SUCCESS);
        std::vector<double> hA(n * n), hB(n * n), hC(n * n, sentinel);
        for (std::size_t i = 0; i < n * n; ++i)
        {
            hA[i] = std::sin(0.37 * static_cast<double>(i) + 0.1);
            hB[i] = std::cos(0.53 * static_cast<double>(i) + 0.2);
        }
        ASSERT_EQ(cudaMalloc(&A_, n * n * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&B_, n * n * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&C_, n * n * sizeof(double)), cudaSuccess);
        ASSERT_EQ(cudaMalloc(&R_, n * n * sizeof(double)), cudaSuccess);
        cudaMemcpy(A_, hA.data(), n * n * sizeof(double),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(B_, hB.data(), n * n * sizeof(double),
                   cudaMemcpyHostToDevice);
        cudaMemcpy(C_, hC.data(), n * n * sizeof(double),
                   cudaMemcpyHostToDevice);
    }

    void TearDown() override
    {
        cudaFree(A_);
        cudaFree(B_);
        cudaFree(C_);
        cudaFree(R_);
        cudaFree(work_);
        cublasDestroy(handle_);
    }

    std::vector<double> copyC()
    {
        std::vector<double> h(n * n);
        cudaMemcpy(h.data(), C_, n * n * sizeof(double),
                   cudaMemcpyDeviceToHost);
        return h;
    }

    static constexpr std::size_t n = 64;
    static constexpr unsigned num_moduli = 14;
    static constexpr double sentinel = 7.0;
    cublasHandle_t handle_ = nullptr;
    double* A_ = nullptr;
    double* B_ = nullptr;
    double* C_ = nullptr;
    double* R_ = nullptr;
    void* work_ = nullptr;
};

TEST_F(Gemmul8WorkspaceGPUTest, NullWorkspaceIsReportedAndLeavesCUntouched)
{
    double const alpha = 1.0, beta = 0.0;
    cublasStatus_t const status = chase::linalg::gemmul8pp::gemmul8Tgemm(
        handle_, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, A_, n, B_, n, &beta,
        C_, n, num_moduli, nullptr);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    EXPECT_NE(status, CUBLAS_STATUS_SUCCESS);
    for (double v : copyC())
    {
        ASSERT_EQ(v, sentinel);
    }
}

TEST_F(Gemmul8WorkspaceGPUTest, AllocatedWorkspaceMatchesDgemm)
{
    std::size_t const bytes =
        chase::linalg::gemmul8pp::workSize<double>(n, n, n, num_moduli);
    ASSERT_GT(bytes, 0u);
    ASSERT_EQ(cudaMalloc(&work_, bytes), cudaSuccess);

    double const alpha = 1.0, beta = 0.0;
    ASSERT_EQ(chase::linalg::gemmul8pp::gemmul8Tgemm(
                  handle_, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, A_, n, B_,
                  n, &beta, C_, n, num_moduli, work_),
              CUBLAS_STATUS_SUCCESS);
    ASSERT_EQ(cublasDgemm(handle_, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha,
                          A_, n, B_, n, &beta, R_, n),
              CUBLAS_STATUS_SUCCESS);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    std::vector<double> c = copyC(), r(n * n);
    cudaMemcpy(r.data(), R_, n * n * sizeof(double), cudaMemcpyDeviceToHost);
    double diff = 0.0, ref = 0.0;
    for (std::size_t i = 0; i < n * n; ++i)
    {
        diff += (c[i] - r[i]) * (c[i] - r[i]);
        ref += r[i] * r[i];
    }
    EXPECT_LT(std::sqrt(diff / ref), 1e-10);
}

#else

TEST(Gemmul8WorkspaceGPUTest, SkippedWithoutGemmul8)
{
    GTEST_SKIP() << "Built without CHASE_OZAKI_GEMMUL8";
}

#endif
