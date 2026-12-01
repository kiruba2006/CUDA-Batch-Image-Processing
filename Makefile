NVCC = nvcc
TARGET = image_processing
SOURCE = main.cu

all: build

build:
	$(NVCC) -O2 -std=c++17 $(SOURCE) -o $(TARGET)

run: build
	./$(TARGET)

clean:
	rm -f $(TARGET)
