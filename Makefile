CXX ?= c++
NVCC ?= nvcc
CXXFLAGS ?= -O3 -std=c++17 -ffp-contract=off
NVCCFLAGS ?= -O3 -std=c++17 --fmad=false -lineinfo
CUDA_ARCH ?=

.PHONY: all cuda clean
all: barenn

barenn: barenn.cpp
	$(CXX) $(CXXFLAGS) -pthread $< -o $@

cuda: barenn-cuda barenn-cuda-inicial

barenn-cuda: barenn.cu barenn.cpp
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) -Xcompiler=-ffp-contract=off,-pthread $< -o $@

barenn-cuda-inicial: barenn.cu barenn.cpp
	$(NVCC) $(NVCCFLAGS) $(CUDA_ARCH) -DBARENN_CUDA_INITIAL -Xcompiler=-ffp-contract=off,-pthread $< -o $@

clean:
	rm -f barenn barenn-cuda barenn-cuda-inicial
