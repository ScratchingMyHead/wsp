// c_roundtrip.c — ground-truth reference: dequantize -> requantize raw tensor
// bytes using llama.cpp's own ggml reference codecs, to validate codec.py.
//
// Usage: ./c_roundtrip <q6_k|q8_0> <input.bin> <output.bin>
// Build:
//   gcc -O2 -I~/llama.cpp/ggml/include -I~/llama.cpp/ggml/src \
//       c_roundtrip.c -o c_roundtrip \
//       -L~/llama.cpp/build/bin -lggml-base -lm
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml.h"
#include "ggml-common.h"
#include "ggml-quants.h"

int main(int argc, char ** argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s <q6_k|q8_0> <in> <out>\n", argv[0]);
        return 2;
    }
    const char * mode = argv[1];
    FILE * fi = fopen(argv[2], "rb");
    if (!fi) { perror("open in"); return 1; }
    fseek(fi, 0, SEEK_END);
    long sz = ftell(fi);
    fseek(fi, 0, SEEK_SET);

    int is_q6k = (strcmp(mode, "q6_k") == 0);
    int blk_bytes = is_q6k ? 210 : 34;
    int qk = is_q6k ? QK_K : QK8_0;
    if (sz % blk_bytes != 0) {
        fprintf(stderr, "size %ld not multiple of %d\n", sz, blk_bytes);
        return 1;
    }
    long nb = sz / blk_bytes;
    unsigned char * raw = malloc(sz);
    if (fread(raw, 1, sz, fi) != (size_t) sz) { fprintf(stderr, "read fail\n"); return 1; }
    fclose(fi);

    float * floats = malloc((size_t) nb * qk * sizeof(float));
    unsigned char * out = malloc(sz);

    if (is_q6k) {
        dequantize_row_q6_K((const block_q6_K *) raw, floats, nb * QK_K);
        quantize_row_q6_K_ref(floats, (block_q6_K *) out, nb * QK_K);
    } else {
        dequantize_row_q8_0((const block_q8_0 *) raw, floats, nb * QK8_0);
        quantize_row_q8_0_ref(floats, (block_q8_0 *) out, nb * QK8_0);
    }

    FILE * fo = fopen(argv[3], "wb");
    if (!fo) { perror("open out"); return 1; }
    fwrite(out, 1, sz, fo);
    fclose(fo);
    fprintf(stderr, "%s: %ld blocks round-tripped\n", mode, nb);
    return 0;
}
