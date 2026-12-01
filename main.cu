
#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <algorithm>

using namespace std;
namespace fs = std::filesystem;

#define CHECK_CUDA(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        cerr << "CUDA Error: " << cudaGetErrorString(err) << endl; \
        exit(1); \
    } \
} while (0)

struct Image {
    int width, height;
    vector<unsigned char> pixels;
};

bool loadPPM(const string& filename, Image& img) {
    ifstream file(filename, ios::binary);
    if (!file) return false;

    string magic;
    int maxValue;

    file >> magic >> img.width >> img.height >> maxValue;
    file.get();

    if (magic != "P6" || maxValue != 255) return false;

    img.pixels.resize(img.width * img.height * 3);

    file.read(reinterpret_cast<char*>(img.pixels.data()),
              img.pixels.size());

    return file.gcount() == static_cast<streamsize>(img.pixels.size());
}

bool savePGM(const string& filename,
             const vector<unsigned char>& pixels,
             int width, int height) {
    ofstream file(filename, ios::binary);
    if (!file) return false;

    file << "P5\n" << width << " " << height << "\n255\n";
    file.write(reinterpret_cast<const char*>(pixels.data()),
               pixels.size());

    return file.good();
}

// CUDA Kernel 1: RGB to Grayscale
__global__ void grayscaleKernel(
    const unsigned char* rgb,
    unsigned char* gray,
    int totalPixels) {

    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < totalPixels) {
        int r = rgb[idx * 3];
        int g = rgb[idx * 3 + 1];
        int b = rgb[idx * 3 + 2];

        gray[idx] = static_cast<unsigned char>(
            0.299f * r + 0.587f * g + 0.114f * b
        );
    }
}

// CUDA Kernel 2: Sobel Edge Detection
__global__ void sobelKernel(
    const unsigned char* input,
    unsigned char* output,
    int width, int height) {

    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;

    if (x == 0 || y == 0 ||
        x == width - 1 || y == height - 1) {
        output[idx] = 0;
        return;
    }

    int gx =
        -input[(y-1)*width + (x-1)]
        + input[(y-1)*width + (x+1)]
        - 2*input[y*width + (x-1)]
        + 2*input[y*width + (x+1)]
        - input[(y+1)*width + (x-1)]
        + input[(y+1)*width + (x+1)];

    int gy =
        -input[(y-1)*width + (x-1)]
        - 2*input[(y-1)*width + x]
        - input[(y-1)*width + (x+1)]
        + input[(y+1)*width + (x-1)]
        + 2*input[(y+1)*width + x]
        + input[(y+1)*width + (x+1)];

    float magnitude = sqrtf(
        static_cast<float>(gx * gx + gy * gy)
    );

    output[idx] = static_cast<unsigned char>(
        fminf(255.0f, magnitude)
    );
}

// CPU Grayscale
void cpuGrayscale(
    const vector<unsigned char>& rgb,
    vector<unsigned char>& gray,
    int totalPixels) {

    for (int i = 0; i < totalPixels; i++) {
        int r = rgb[i*3];
        int g = rgb[i*3+1];
        int b = rgb[i*3+2];

        gray[i] = static_cast<unsigned char>(
            0.299f*r + 0.587f*g + 0.114f*b
        );
    }
}

// CPU Sobel
void cpuSobel(
    const vector<unsigned char>& input,
    vector<unsigned char>& output,
    int width, int height) {

    for (int y = 0; y < height; y++) {
        for (int x = 0; x < width; x++) {

            int idx = y * width + x;

            if (x == 0 || y == 0 ||
                x == width-1 || y == height-1) {
                output[idx] = 0;
                continue;
            }

            int gx =
                -input[(y-1)*width + (x-1)]
                + input[(y-1)*width + (x+1)]
                - 2*input[y*width + (x-1)]
                + 2*input[y*width + (x+1)]
                - input[(y+1)*width + (x-1)]
                + input[(y+1)*width + (x+1)];

            int gy =
                -input[(y-1)*width + (x-1)]
                - 2*input[(y-1)*width + x]
                - input[(y-1)*width + (x+1)]
                + input[(y+1)*width + (x-1)]
                + 2*input[(y+1)*width + x]
                + input[(y+1)*width + (x+1)];

            float magnitude = sqrtf(
                static_cast<float>(gx*gx + gy*gy)
            );

            output[idx] = static_cast<unsigned char>(
                fminf(255.0f, magnitude)
            );
        }
    }
}

int main() {

    string inputDir = "data/input";
    string grayDir = "output/grayscale";
    string edgeDir = "output/edges";

    fs::create_directories(grayDir);
    fs::create_directories(edgeDir);
    fs::create_directories("results");

    ofstream csv("results/performance.csv");

    if (!csv) {
        cerr << "Could not create performance CSV." << endl;
        return 1;
    }

    csv << "image,cpu_ms,gpu_ms,speedup\n";

    vector<fs::path> files;

    for (const auto& entry : fs::directory_iterator(inputDir)) {
        if (entry.path().extension() == ".ppm") {
            files.push_back(entry.path());
        }
    }

    sort(files.begin(), files.end());

    int processed = 0;
    double totalCpuMs = 0;
    double totalGpuMs = 0;

    for (const auto& path : files) {

        Image img;

        if (!loadPPM(path.string(), img)) {
            cerr << "Could not read " << path << endl;
            continue;
        }

        int width = img.width;
        int height = img.height;
        int totalPixels = width * height;

        vector<unsigned char> cpuGray(totalPixels);
        vector<unsigned char> cpuEdges(totalPixels);
        vector<unsigned char> gpuGray(totalPixels);
        vector<unsigned char> gpuEdges(totalPixels);

        auto cpuStart = chrono::high_resolution_clock::now();

        cpuGrayscale(img.pixels, cpuGray, totalPixels);
        cpuSobel(cpuGray, cpuEdges, width, height);

        auto cpuEnd = chrono::high_resolution_clock::now();

        double cpuMs = chrono::duration<double, milli>(
            cpuEnd - cpuStart
        ).count();

        unsigned char *dRgb, *dGray, *dEdges;

        CHECK_CUDA(cudaMalloc(
            reinterpret_cast<void**>(&dRgb),
            img.pixels.size()
        ));

        CHECK_CUDA(cudaMalloc(
            reinterpret_cast<void**>(&dGray),
            totalPixels
        ));

        CHECK_CUDA(cudaMalloc(
            reinterpret_cast<void**>(&dEdges),
            totalPixels
        ));

        auto gpuStart = chrono::high_resolution_clock::now();

        CHECK_CUDA(cudaMemcpy(
            dRgb, img.pixels.data(),
            img.pixels.size(),
            cudaMemcpyHostToDevice
        ));

        int threads = 256;
        int blocks = (totalPixels + threads - 1) / threads;

        grayscaleKernel<<<blocks, threads>>>(
            dRgb, dGray, totalPixels
        );

        CHECK_CUDA(cudaGetLastError());

        dim3 sobelThreads(16, 16);

        dim3 sobelBlocks(
            (width + 15) / 16,
            (height + 15) / 16
        );

        sobelKernel<<<sobelBlocks, sobelThreads>>>(
            dGray, dEdges, width, height
        );

        CHECK_CUDA(cudaGetLastError());

        CHECK_CUDA(cudaDeviceSynchronize());

        CHECK_CUDA(cudaMemcpy(
            gpuGray.data(), dGray,
            totalPixels,
            cudaMemcpyDeviceToHost
        ));

        CHECK_CUDA(cudaMemcpy(
            gpuEdges.data(), dEdges,
            totalPixels,
            cudaMemcpyDeviceToHost
        ));

        auto gpuEnd = chrono::high_resolution_clock::now();

        double gpuMs = chrono::duration<double, milli>(
            gpuEnd - gpuStart
        ).count();

        CHECK_CUDA(cudaFree(dRgb));
        CHECK_CUDA(cudaFree(dGray));
        CHECK_CUDA(cudaFree(dEdges));

        string name = path.stem().string();

        savePGM(
            grayDir + "/" + name + "_gray.pgm",
            gpuGray, width, height
        );

        savePGM(
            edgeDir + "/" + name + "_edges.pgm",
            gpuEdges, width, height
        );

        double speedup = gpuMs > 0 ? cpuMs / gpuMs : 0;

        csv << name << ","
            << fixed << setprecision(6)
            << cpuMs << ","
            << gpuMs << ","
            << speedup << "\n";

        totalCpuMs += cpuMs;
        totalGpuMs += gpuMs;

        processed++;

        if (processed % 10 == 0) {
            cout << "Processed " << processed
                 << " images" << endl;
        }
    }

    csv.close();

    cout << "\n========== PROJECT RESULTS ==========\n";

    cout << "Images processed: " << processed << endl;
    cout << "Total CPU time: " << totalCpuMs << " ms\n";
    cout << "Total GPU time: " << totalGpuMs << " ms\n";

    if (totalGpuMs > 0) {
        cout << "Overall speedup: "
             << totalCpuMs / totalGpuMs << "x\n";
    }

    cout << "Grayscale images: " << grayDir << endl;
    cout << "Edge images: " << edgeDir << endl;
    cout << "Performance CSV: results/performance.csv"
         << endl;

    return processed > 0 ? 0 : 1;
}
