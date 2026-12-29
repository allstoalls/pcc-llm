"""Trellis codebooks for the 1214 TQ2 GGUF.

Trellis centroids from antirez/ds4 (f2593ef), metal/trellis.h.

MIT License

Copyright (c) 2026 The ds4.c authors
Copyright (c) 2023-2026 The ggml authors
Copyright (c) 2023 DeepSeek

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

TQ2 = (
    -1.31610, -0.30397,  0.43463,  1.42808,  0.24220,  0.22985, -0.55575,  2.58369,
     1.75592, -1.17208,  0.10820, -1.03689, -0.58660,  2.03734,  0.58564, -1.66989,
    -0.31458, -0.19864,  1.12584, -0.98017,  1.17941, -0.53847,  0.27665,  0.14139,
    -0.26861,  1.68328, -0.71419,  0.60874,  0.19890, -0.82437, -2.39503, -0.65392,
     0.46010,  1.07499, -1.39703, -0.14582, -0.52058,  1.16310, -1.62804,  0.98824,
    -1.15376,  0.59061,  1.93707, -0.17050,  0.94545, -0.03206, -0.18604,  1.01775,
     1.43415,  0.33520,  0.16759, -2.24266, -1.52339, -1.60344,  1.26719, -0.69559,
     0.54369, -0.22246,  0.90587,  1.63302, -1.89113,  0.76737, -1.01516,  0.09183,
    -1.22833, -1.02361, -0.50415,  0.65498,
)

TQ25 = (
    -1.45961, -0.43115,  0.42657,  1.47604,  0.87585,  0.35694, -0.42197,  0.09393,
    -0.63523,  2.53063,  1.01095,  1.66801, -2.04037, -1.43778,  0.40759, -0.56303,
    -0.14965, -0.90229, -1.59024, -1.01386,  0.18229,  0.85460, -0.93892, -0.19821,
     0.52437, -0.48804,  0.01439,  1.03794, -1.17646,  1.50853, -2.57535, -1.72592,
     1.40182, -0.11502,  1.93287,  0.56636,  0.36670, -0.97861, -0.78520,  0.21812,
    -0.22456,  0.92604, -1.71701, -1.13031, -0.50405, -0.19004,  0.06118, -0.65817,
     0.62503, -1.78654,  1.75593,  0.88106,  1.46257,  0.51764,  0.80069, -1.52226,
    -0.94743,  0.02351, -0.39659, -0.52144, -1.31737,  1.29970,  2.55613,  1.21487,
    -2.46290,  1.97223,  0.50991,  0.07541,
)
