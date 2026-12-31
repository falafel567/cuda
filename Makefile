NVCC = nvcc
NVCCFLAGS = -O3 -Xcompiler -fopenmp
TARGET = stencil
SRCS = src/main.cu src/cpu_omp.cpp src/gpu_opt.cu src/gpu_bad.cu

all: $(TARGET)

$(TARGET): $(SRCS) src/common.h
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $(TARGET)

clean:
	rm -f $(TARGET)
