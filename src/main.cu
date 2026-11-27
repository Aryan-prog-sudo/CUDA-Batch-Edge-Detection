#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

using namespace std;

constexpr int BlockSize = 16;

__constant__ float kGaussian[5][5] = {
    {1, 4, 6, 4, 1},
    {4, 16, 24, 16, 4},
    {6, 24, 36, 24, 6},
    {4, 16, 24, 16, 4},
    {1, 4, 6, 4, 1}
};

struct Options{
    string InputDirectory = "data/input";
    string OutputDirectory = "data/output";
    string LogFile = "data/output/timings.csv";
    int Threshold = 0;
    //0 means gradient magnitude output, greater than 0 means binary edges
};

void CheckCuda(cudaError_t Error, const char* Message){
    if(Error!=cudaSuccess){
        fprintf(stderr, "CUDA error in %s: %s\n", Message, cudaGetErrorString(Error));
        exit(EXIT_FAILURE);
    }
}

//Reads a pixel with clamp to edge boundary handling
__device__ float Pixel(const uint8_t* Image, int Width, int Height, int X, int Y){
    X = min(max(X,0), Width-1);//Clamp to edge
    Y = min(max(Y,0), Height-1);//Clamp to edge
    return static_cast<float>(Image[(Y*Width)+X]);
}

//5x5 Gaussian blur, one thread per output pixel
__global__ void GaussianBlurKernel(const uint8_t* InputImage, uint8_t* OutputImage, int Width, int Height){
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if(x>=Width||y>=Height) return;
    float Sum = 0.0f;
    for(int dy=-2;dy<=2;dy++){
        for(int dx=-2;dx<=2;dx++){
            Sum += kGaussian[dy+2][dx+2] * Pixel(InputImage, Width, Height, x+dx, y+dy);
        }
    }
    OutputImage[(y*Width)+x] = static_cast<uint8_t>(Sum/256.0f+0.5f);
}

//Sobel edge detection, one thread per output pixel
__global__ void SobelKernel(const uint8_t* InputImage, uint8_t* OutputImage, int Width, int Height, int Threshold){
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if(x>=Width||y>=Height) return;

    float tl = Pixel(InputImage, Width, Height, x-1, y-1);
    float tc = Pixel(InputImage, Width, Height, x, y-1);
    float tr = Pixel(InputImage, Width, Height, x+1, y-1);
    float ml = Pixel(InputImage, Width, Height, x-1, y);
    float mr = Pixel(InputImage, Width, Height, x+1, y);
    float bl = Pixel(InputImage, Width, Height, x-1, y+1);
    float bc = Pixel(InputImage, Width, Height, x, y+1);
    float br = Pixel(InputImage, Width, Height, x+1, y+1);

    float gx = (tr + 2.0f * mr + br) - (tl + 2.0f * ml + bl);
    float gy = (bl + 2.0f * bc + br) - (tl + 2.0f * tc + tr);
    float Magnitude = sqrtf((gx*gx)+(gy*gy));

    uint8_t EdgeValue;
    if(Threshold>0){
        if(Magnitude>Threshold) EdgeValue = 255;
        else EdgeValue = 0;
    }
    else EdgeValue = static_cast<uint8_t>(fminf(Magnitude, 255.0f));
    OutputImage[(y*Width)+x] = EdgeValue;
}

void PrintUsage(const char* ProgramName){
    printf("Usage %s [Options]\n", ProgramName);
    printf("--input DIR <path> : Input directory containing images (default: data/input)\n");
    printf("--output DIR <path> : Output directory for processed images (default: data/output)\n");
    printf("--log FILE <path> : Log file for timings (default: data/output/timings.csv)\n");
    printf("--threshold VALUE <int> : Threshold for edge detection (default: 0)\n");
    printf("--help : Show this help message\n");
}

bool ParseArguments(int argc, char** argv, Options* options){
    for(int i=1;i<argc;i++){
        string Argument = argv[i];
        if(Argument=="--input" && i+1<argc){
            options->InputDirectory = argv[++i];
        }
        else if(Argument=="--output" && i+1<argc){
            options->OutputDirectory = argv[++i];
        }
        else if(Argument=="--log" && i+1<argc){
            options->LogFile = argv[++i];
        }
        else if(Argument=="--threshold" && i+1<argc){
            options->Threshold = atoi(argv[++i]);
        }
        else if(Argument=="--help"){
            PrintUsage(argv[0]);
            return false;
        }
        else{
            fprintf(stderr, "Unknown argument: %s\n", Argument.c_str());
            PrintUsage(argv[0]);
            return false;
        }
    }
    return true;
}

vector<filesystem::path> ListImageFiles(const string& Directory){
    vector<filesystem::path> Files;
    if(!filesystem::is_directory(Directory)) return Files;
    for(const auto& Entry: filesystem::directory_iterator(Directory)){
        string Extension = Entry.path().extension().string();
        if(Extension==".png"||Extension==".jpg"||Extension==".jpeg"||Extension==".bmp"||Extension==".pgm"){
            Files.push_back(Entry.path());
        }
    }
    sort(Files.begin(), Files.end());
    return Files;
}

int main(int argc, char** argv){
    Options options;
    if(!ParseArguments(argc, argv, &options)){
        return EXIT_FAILURE;
    }
    vector<filesystem::path> ImageFiles = ListImageFiles(options.InputDirectory);
    if(ImageFiles.empty()){
        fprintf(stderr, "No image files found in directory: %s\n", options.InputDirectory.c_str());
        return EXIT_FAILURE;
    }
    filesystem::create_directories(options.OutputDirectory);
    filesystem::path log_path(options.LogFile);
    if(log_path.has_parent_path()){
        filesystem::create_directories(log_path.parent_path());
    }
    cudaDeviceProp DeviceProp;
    CheckCuda(cudaGetDeviceProperties(&DeviceProp, 0), "cudaGetDeviceProperties");
    printf("GPU: %s\n", DeviceProp.name);
    printf("Processing %zu images from %s (Threshold = %d)\n", ImageFiles.size(), options.InputDirectory.c_str(), options.Threshold);
    ofstream log(options.LogFile);
    log<<"file,width,height,kernel_ms\n";

    uint8_t* d_input = nullptr;
    uint8_t* d_blurred = nullptr;
    uint8_t* d_edges = nullptr;
    size_t Capacity = 0;

    cudaEvent_t Start, Stop;
    CheckCuda(cudaEventCreate(&Start), "cudaEventCreate");
    CheckCuda(cudaEventCreate(&Stop), "cudaEventCreate");

    int Processed = 0;
    long long TotalPixels = 0;
    float TotalKernel_ms = 0.0f;
    //Warm-up launch so one-time CUDA setup is not counted in the timings
    GaussianBlurKernel<<<1, 1>>>(nullptr, nullptr, 0, 0);
    SobelKernel<<<1, 1>>>(nullptr, nullptr, 0, 0, 0);
    CheckCuda(cudaDeviceSynchronize(), "Warm-up");

    auto WallStart = chrono::steady_clock::now();

    for(size_t i=0;i<ImageFiles.size();i++){
        const filesystem::path& ImagePath = ImageFiles[i];
        int Width = 0, Height = 0, Channels = 0;
        //Load as 1 channel, stb converts colour images to grayscale
        uint8_t* HostImage = stbi_load(ImagePath.string().c_str(), &Width, &Height, &Channels, 1);
        if(HostImage==nullptr){
            fprintf(stderr, "Skipping %s: %s\n", ImagePath.string().c_str(), stbi_failure_reason());
            continue;
        }

        size_t NumBytes = static_cast<size_t>(Width)*Height;
        //Grow device buffers only when a bigger image arrives
        if(NumBytes>Capacity){
            cudaFree(d_input);
            cudaFree(d_blurred);
            cudaFree(d_edges);
            CheckCuda(cudaMalloc(&d_input, NumBytes), "cudaMalloc input");
            CheckCuda(cudaMalloc(&d_blurred, NumBytes), "cudaMalloc blurred");
            CheckCuda(cudaMalloc(&d_edges, NumBytes), "cudaMalloc edges");
            Capacity = NumBytes;
        }

        CheckCuda(cudaMemcpy(d_input, HostImage, NumBytes, cudaMemcpyHostToDevice), "cudaMemcpy HostToDevice");
        stbi_image_free(HostImage);

        dim3 Block(BlockSize, BlockSize);
        dim3 Grid((Width+BlockSize-1)/BlockSize, (Height+BlockSize-1)/BlockSize);

        cudaEventRecord(Start);
        GaussianBlurKernel<<<Grid, Block>>>(d_input, d_blurred, Width, Height);
        SobelKernel<<<Grid, Block>>>(d_blurred, d_edges, Width, Height, options.Threshold);
        cudaEventRecord(Stop);
        CheckCuda(cudaGetLastError(), "Kernel launch");
        CheckCuda(cudaEventSynchronize(Stop), "cudaEventSynchronize");

        float Kernel_ms = 0.0f;
        cudaEventElapsedTime(&Kernel_ms, Start, Stop);

        vector<uint8_t> Result(NumBytes);
        CheckCuda(cudaMemcpy(Result.data(), d_edges, NumBytes, cudaMemcpyDeviceToHost), "cudaMemcpy DeviceToHost");

        filesystem::path OutputPath = filesystem::path(options.OutputDirectory)/(ImagePath.stem().string()+"_edges.png");
        if(!stbi_write_png(OutputPath.string().c_str(), Width, Height, 1, Result.data(), Width)){
            fprintf(stderr, "Failed to write %s\n", OutputPath.string().c_str());
        }

        log<<ImagePath.filename().string()<<","<<Width<<","<<Height<<","<<Kernel_ms<<"\n";
        printf("[%3zu/%zu] %-20s %5dx%-5d %.3f ms\n", i+1, ImageFiles.size(), ImagePath.filename().string().c_str(), Width, Height, Kernel_ms);

        Processed++;
        TotalPixels += NumBytes;
        TotalKernel_ms += Kernel_ms;
    }

    double Wall_s = chrono::duration<double>(chrono::steady_clock::now()-WallStart).count();
    double MegaPixels = TotalPixels/1e6;

    printf("\n===== Summary =====\n");
    printf("Images processed   : %d\n", Processed);
    printf("Total megapixels   : %.2f\n", MegaPixels);
    printf("GPU kernel time    : %.2f ms\n", TotalKernel_ms);
    printf("Kernel throughput  : %.1f Mpix/s\n", MegaPixels/(TotalKernel_ms/1000.0));
    printf("Wall time (I/O+GPU): %.2f s\n", Wall_s);

    cudaEventDestroy(Start);
    cudaEventDestroy(Stop);
    cudaFree(d_input);
    cudaFree(d_blurred);
    cudaFree(d_edges);
    return EXIT_SUCCESS;
}