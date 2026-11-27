NVCC      ?= nvcc
NVCCFLAGS := -O2 -std=c++17 -Ilib
TARGET    := bin/edge_detect.exe
SRC       := src/main.cu

all: $(TARGET)

$(TARGET): $(SRC)
	mkdir -p bin
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $(TARGET)

run: $(TARGET)
	./run.sh

clean:
	rm -f $(TARGET)

.PHONY: all run clean