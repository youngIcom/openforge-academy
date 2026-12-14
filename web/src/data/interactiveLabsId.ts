export interface LabTranslation {
  title: string
  prompt: string
  hint: string
}

export interface QuizTranslation {
  question: string
  options: string[]
  explanation: string
}

export const SANDBOX_TRANSLATION_ID = {
  title: 'Scratchpad Python Interaktif',
  prompt: (lessonTitle: string) =>
    `Bereksperimenlah dengan perhitungan Python, matematika tensor, atau cuplikan kode sambil mempelajari "${lessonTitle}".`,
  hint: 'Gunakan `print(...)` untuk memeriksa hasil perhitungan. Modul standar Python (`math`, `statistics`, `json`) siap dipakai langsung.',
}

export const LAB_TRANSLATIONS_ID: Record<string, LabTranslation> = {
  'gpu-upgrade-economics': {
    title: 'Lab Ekonomi Upgrade GPU ($/1M Token)',
    prompt:
      'Implementasikan `cost_per_million_tokens(hourly_rate_usd, tokens_per_sec)` dan `is_upgrade_worth_it(old_rate, old_tps, new_rate, new_tps)` untuk membandingkan generasi GPU berdasarkan biaya per 1 juta token.',
    hint: 'Ada 3600 detik dalam 1 jam. $/1M token = (hourly_rate_usd / (tokens_per_sec * 3600)) * 1_000_000.',
  },
  'roofline-classifier': {
    title: 'Lab Roofline & Arithmetic Intensity',
    prompt:
      'Implementasikan `arithmetic_intensity(flops, bytes_moved)` (FLOPs/byte) dan `classify_op(flops, bytes_moved, ridge_point=200.0)` yang mengembalikan `"memory-bound"` jika intensitas < ridge_point, selain itu `"compute-bound"`.',
    hint: 'Arithmetic intensity = flops / bytes_moved. Bandingkan secara ketat terhadap `ridge_point`.',
  },
  'checkpoint-io-estimator': {
    title: 'Lab Ukuran Checkpoint & Waktu Tulis Storage',
    prompt:
      'Implementasikan `checkpoint_size_gib(params_billions, bytes_per_param=16)` dan `write_time_seconds(size_gib, bandwidth_gib_s)` untuk memperkirakan jeda penulisan checkpoint.',
    hint: '1 miliar = 1e9. 1 GiB = 1024**3 byte. `write_time_seconds = size_gib / bandwidth_gib_s`.',
  },
  'ring-allreduce-volume': {
    title: 'Lab Volume Komunikasi Ring AllReduce',
    prompt:
      'Implementasikan `ring_allreduce_bytes_per_rank(tensor_bytes, num_ranks)` yang mengembalikan total byte terkirim per rank (`2 * (N - 1) / N * tensor_bytes`, atau `0.0` saat `num_ranks <= 1`).',
    hint: 'Ring AllReduce terdiri atas fase ReduceScatter dan AllGather, masing-masing memindahkan (N - 1) / N dari ukuran tensor.',
  },
  'global-batch-solver': {
    title: 'Solver Global Batch & Grad-Accum SLURM',
    prompt:
      'Implementasikan `compute_grad_accum(global_batch_size, micro_batch_size, dp_world_size)`. Bangkitkan `ValueError` jika `global_batch_size` tidak habis dibagi `micro_batch_size * dp_world_size`.',
    hint: 'Hitung `step_batch = micro_batch_size * dp_world_size`. Periksa `global_batch_size % step_batch != 0`.',
  },
  'mixed-precision-memory': {
    title: 'Kalkulator Memori Pelatihan Mixed-Precision',
    prompt:
      'Implementasikan `mixed_precision_training_gib(params_billions, include_master_weights=True)`. Dengan master weights: 2B params + 2B grads + 4B fp32 master + 8B state Adam = 16 B/param; tanpa master weights: 8 B/param.',
    hint: '`total_bytes = params_billions * 1e9 * (16 if include_master_weights else 8)`. Bagi dengan `1024**3` untuk GiB.',
  },
  '3d-parallelism-topology': {
    title: 'Topologi Paralelisme 3D & Pemetaan Rank',
    prompt:
      'Implementasikan `compute_dp_degree(total_gpus, tp, pp)` (bangkitkan `ValueError` jika tidak habis dibagi) dan `rank_coords(global_rank, tp, pp)` yang mengembalikan `(dp_rank, pp_rank, tp_rank)` dengan TP terdalam, PP tengah, DP terluar.',
    hint: '`tp_rank = global_rank % tp`, `pp_rank = (global_rank // tp) % pp`, `dp_rank = global_rank // (tp * pp)`.',
  },
  'mfu-calculator': {
    title: 'Lab Model FLOPs Utilization (MFU)',
    prompt:
      'Implementasikan `compute_mfu(tokens_per_sec_per_gpu, num_params, gpu_peak_tflops)` menggunakan aproksimasi Transformer standar `6 * num_params` FLOPs per token.',
    hint: '`achieved_flops = 6 * num_params * tokens_per_sec_per_gpu`. `peak_flops = gpu_peak_tflops * 1e12`.',
  },
  'cosine-lr-warmup': {
    title: 'Jadwal Cosine LR dengan Linear Warmup',
    prompt:
      'Implementasikan `cosine_lr(step, total_steps, warmup_steps, max_lr, min_lr=0.0)` dengan warmup linear untuk `step < warmup_steps`, peluruhan kosinus hingga `total_steps`, dan `min_lr` sesudahnya.',
    hint: 'Impor `math`. Untuk fase kosinus: `progress = (step - warmup_steps) / (total_steps - warmup_steps)` dan `0.5 * (1 + math.cos(math.pi * progress))`.',
  },
  'kv-cache-calculator': {
    title: 'Lab Memori KV Cache (MHA vs. GQA)',
    prompt:
      'Implementasikan `kv_cache_bytes(batch_size, seq_len, num_layers, num_kv_heads, head_dim, bytes_per_elem=2)` untuk mengukur penghematan RAM KV cache oleh Grouped-Query Attention.',
    hint: 'Kalikan `2` (Key + Value) * `batch_size * seq_len * num_layers * num_kv_heads * head_dim * bytes_per_elem`.',
  },
  'grad-norm-and-nan-guard': {
    title: 'Gradient Norm Clipping & Penjaga NaN/Inf',
    prompt:
      'Implementasikan `has_non_finite(grads)` (True jika ada nilai NaN/Inf), dan `clip_grad_norm(grads, max_norm)` yang mengembalikan `(total_norm, clipped_list)` dengan menskalakan gradien jika `total_norm > max_norm`.',
    hint: 'Gunakan `math.isnan(g) or math.isinf(g)` dan `total_norm = math.sqrt(sum(g * g for g in grads))`.',
  },
  'numerical-allclose': {
    title: 'Helper Pengujian Toleransi Numerik (`allclose`)',
    prompt:
      'Implementasikan `allclose(a, b, rtol=1e-5, atol=1e-8)` sesuai logika toleransi PyTorch/NumPy: kembalikan False jika panjang berbeda, selain itu True jika dan hanya jika `abs(x - y) <= atol + rtol * abs(y)` untuk tiap pasangan.',
    hint: 'Periksa `len(a) != len(b)` terlebih dahulu, lalu iterasi dengan `zip(a, b)`.',
  },
  'dl-sigmoid-bce': {
    title: 'Lab Sigmoid & Binary Cross-Entropy Loss',
    prompt:
      'Implementasikan `sigmoid(z)` (`1 / (1 + math.exp(-z))`) dan `binary_cross_entropy(y_true, y_pred)` atas daftar label dan probabilitas (clamp `p` ke `[1e-15, 1 - 1e-15]`).',
    hint: 'Gunakan `eps = 1e-15`, `p = min(max(p, eps), 1.0 - eps)`, lalu rata-ratakan `-(y * math.log(p) + (1 - y) * math.log(1 - p))` sepanjang `len(y_true)`.',
  },
  'dl-l2-and-dropout': {
    title: 'Lab Regularisasi L2 & Inverted Dropout',
    prompt:
      'Implementasikan `l2_regularization_term(weights, lambd, m)` (`(lambd / (2 * m)) * sum(w*w)`) dan `inverted_dropout(activations, mask, keep_prob)` yang menskalakan unit aktif sebesar `1 / keep_prob`.',
    hint: 'Untuk inverted dropout: `[a * m_i / keep_prob for a, m_i in zip(activations, mask)]`.',
  },
  'dl-precision-recall-f1': {
    title: 'Lab Evaluasi Precision, Recall & F1',
    prompt:
      'Implementasikan `classification_metrics(tp, fp, fn)` yang mengembalikan `(precision, recall, f1)`. Kembalikan `0.0` dengan aman jika penyebut bernilai nol.',
    hint: '`precision = tp / (tp + fp)`, `recall = tp / (tp + fn)`, `f1 = 2 * p * r / (p + r)`.',
  },
  'dl-conv2d-output-shape': {
    title: 'Kalkulator Dimensi Output Conv2D & Padding',
    prompt:
      'Implementasikan `conv2d_output_dim(n_in, kernel_size, padding=0, stride=1)` (`floor((n_in + 2*padding - kernel_size) / stride) + 1`) dan `same_padding(kernel_size)` (`(kernel_size - 1) // 2`).',
    hint: 'Gunakan `math.floor((n_in + 2 * padding - kernel_size) / stride) + 1`.',
  },
  'dl-stable-softmax': {
    title: 'Softmax Stabil Secara Numerik (Sequence & Attention)',
    prompt:
      'Implementasikan `stable_softmax(logits)` dengan mengurangi `max(logits)` sebelum menghitung `math.exp(...)` agar logit sequence/attention yang besar tidak mengalami overflow.',
    hint: '`m = max(logits)`; `exps = [math.exp(x - m) for x in logits]`; `total = sum(exps)`; `return [e / total for e in exps]`.',
  },
  'dlh-activations-gd': {
    title: 'Lab Fungsi Aktivasi, MSE Loss & Gradient Descent',
    prompt:
      'Implementasikan `relu(x)`, `leaky_relu(x, alpha=0.01)`, `mse_loss(y_true, y_pred)`, dan `sgd_step(w, grad, lr)` yang mengembalikan `w - lr * grad`.',
    hint: '`relu(x) = max(0.0, x)`, `leaky_relu(x, alpha) = x if x > 0 else alpha * x`, `mse_loss = sum((a - b)**2 for a, b in zip(y_true, y_pred)) / len(y_true)`.',
  },
  'dlh-early-stopping': {
    title: 'Lab Simulator Early Stopping',
    prompt:
      'Implementasikan `simulate_early_stopping(val_losses, patience)` yang mengembalikan `(stopped_epoch, best_epoch, best_loss)` dengan penomoran epoch berbasis 1. Berhenti begitu `patience` epoch berturut-turut gagal mengalahkan `best_loss` secara ketat.',
    hint: 'Lacak `best_loss = float("inf")`, `best_epoch = 0`, dan `no_improve = 0`. Iterasi dengan `for epoch, loss in enumerate(val_losses, start=1): ...`.',
  },
  'cv-bbox-iou': {
    title: 'Lab Bounding Box IoU & Klasifikasi Deteksi (TP/FP)',
    prompt:
      'Implementasikan `compute_iou(box_a, box_b)` untuk kotak `[x1, y1, x2, y2]` dan `classify_detection(iou, pred_cls, gt_cls, iou_thresh=0.5)` yang mengembalikan `"TP"` jika `iou >= iou_thresh` dan `pred_cls == gt_cls`, selain itu `"FP"`.',
    hint: 'Irisan: `inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))`, `inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))`. Gabungan = `area_a + area_b - inter_area`.',
  },
  'cv-latency-fps': {
    title: 'Lab Benchmark Latency End-to-End, FPS & p95',
    prompt:
      'Implementasikan `end_to_end_fps(pre_ms, inf_ms, nms_ms)` (`1000.0 / (pre_ms + inf_ms + nms_ms)`) dan `latency_p95(latencies_ms)` untuk menghitung persentil ke-95 menggunakan indeks *nearest-rank* pada daftar terurut (`sorted_vals[math.ceil(0.95 * n) - 1]`).',
    hint: 'Jumlahkan ketiga tahap untuk latency end-to-end. Untuk p95: urutkan naik, lalu `idx = max(0, math.ceil(0.95 * len(vals)) - 1)`.',
  },
}

export const QUIZ_TRANSLATIONS_ID: Record<string, QuizTranslation> = {
  u1: {
    question: 'Apa metrik utama untuk menentukan apakah GPU generasi lebih baru layak dengan tarif sewa per jam yang lebih tinggi?',
    options: [
      'Puncak FP4 TFLOPS di lembar spesifikasi',
      'Biaya dolar aktual per satu juta token (atau per langkah pelatihan)',
      'Total kapasitas VRAM tanpa memperhatikan bandwidth memori',
      'Daya TDP semata',
    ],
    explanation: 'GPU yang lebih cepat hanya menghemat biaya jika peningkatan throughput aktualnya melampaui selisih harga sewanya ($/1M token).',
  },
  u2: {
    question: 'Jika B200 berharga 1,8x lebih mahal per jam daripada H200, berapa percepatan throughput aktual minimal agar impas?',
    options: ['1,2x', '1,5x', '1,8x', '3,6x'],
    explanation: 'Titik impas terjadi saat Throughput_baru / Throughput_lama == Harga_baru / Harga_lama (1,8x).',
  },
  u3: {
    question: 'Mengapa GPU yang di-upgrade bisa menghasilkan percepatan di bawah klaim TFLOPS teoretis pada beban kerja yang sama?',
    options: [
      'Overhead jaringan/komunikasi, pemuatan data CPU, atau bottleneck bandwidth memori',
      'Python otomatis membatasi GPU yang lebih baru',
      'Bobot FP32 menjadi lebih besar di arsitektur baru',
      'Loss scaling dimatikan secara default',
    ],
    explanation: 'Pelatihan end-to-end sering terhambat oleh latensi AllReduce, I/O penyimpanan, atau operasi kecil yang belum di-fuse daripada sekadar matmul TFLOPS.',
  },
  ca1: {
    question: 'Saat suatu operasi memiliki arithmetic intensity rendah (FLOPs per byte yang dipindah), apa yang membatasi kecepatannya?',
    options: [
      'Puncak TFLOPS Tensor Core',
      'Bandwidth memori HBM',
      'Lebar jalur PCIe saat langkah pelatihan',
      'IOPS disk',
    ],
    explanation: 'Di bawah titik ridge roofline, kernel menghabiskan sebagian besar waktunya menunggu baca/tulis HBM (memory-bound).',
  },
  ca2: {
    question: 'Teknik apa yang langsung meningkatkan arithmetic intensity untuk rantai operasi elementwise seperti LayerNorm + Dropout + Residual?',
    options: [
      'Mengurangi batch size menjadi 1',
      'Kernel fusion (menyimpan tensor antara di SRAM/register)',
      'Mengubah bobot ke FP64',
      'Mematikan Tensor Core',
    ],
    explanation: 'Menggabungkan (fusing) operasi menghindari perjalanan bolak-balik tensor antara ke HBM, sehingga efisiensi memori meningkat drastis.',
  },
  ca3: {
    question: 'Mengapa perkalian matriks padat besar (GEMM) umumnya bersifat compute-bound pada GPU modern?',
    options: [
      'Penggunaan ulang data antar tile memberi arithmetic intensity O(N)',
      'GEMM melewati memori GPU sepenuhnya',
      'GEMM dieksekusi di CPU host',
      'GEMM menggunakan nol register',
    ],
    explanation: 'Karena setiap tile yang dimuat ikut dalam banyak operasi multiply-add, FLOPs tumbuh kubik sedangkan lalu lintas memori tumbuh kuadratik.',
  },
  st1: {
    question: 'Mengapa scratch storage NVMe lokal lebih disukai daripada filesystem jaringan bersama untuk mengacak dataset ketika node punya SSD lokal cepat?',
    options: [
      'NVMe lokal menghindari perebutan metadata/jaringan bersama di ratusan node',
      'Filesystem jaringan tidak bisa menyimpan file biner',
      'NVMe otomatis menokenisasi teks',
      'Filesystem bersama hanya bekerja dengan FP16',
    ],
    explanation: 'Ratusan rank yang membanjiri server metadata Lustre/NFS bersama dengan pembacaan acak kecil dapat membuat seluruh klaster macet.',
  },
  st2: {
    question: 'Bagaimana mencegah jeda pelatihan ber-menit-menit saat menyimpan checkpoint berukuran ratusan GB?',
    options: [
      'Simpan checkpoint hanya pada epoch ke-100',
      'Gunakan checkpointing asinkron (salin ke RAM CPU, tulis ke disk di latar belakang)',
      'Jalankan `sync` setiap langkah optimizer',
      'Matikan buffer momentum Adam',
    ],
    explanation: 'Checkpointing asinkron menyalin state ke memori host dengan cepat sehingga GPU bisa lanjut melatih sementara thread latar belakang menulis ke storage.',
  },
  st3: {
    question: 'Alat apa yang umum dipakai untuk menguji throughput baca/tulis sekuensial dan acak pada filesystem?',
    options: ['fio', 'nccl-tests', 'nvidia-smi', 'pytest'],
    explanation: '`fio` (Flexible I/O Tester) mengukur bandwidth sekuensial/acak dan IOPS pada NVMe lokal maupun filesystem paralel bersama.',
  },
  nc1: {
    question: 'Kolektif mana yang menjumlahkan gradien dari setiap rank lalu membagikan hasil yang sama ke setiap rank?',
    options: ['Broadcast', 'Scatter', 'AllReduce', 'Gather'],
    explanation: 'AllReduce mereduksi nilai di semua rank dan meninggalkan tensor hasil penuh di setiap rank.',
  },
  nc2: {
    question: 'Dua kolektif mana yang bersama-sama membentuk Ring AllReduce (dan dipakai langsung di ZeRO/FSDP)?',
    options: [
      'Broadcast + Gather',
      'ReduceScatter + AllGather',
      'AllToAll + Scatter',
      'Hanya Send + Recv',
    ],
    explanation: 'ReduceScatter memecah dan mereduksi gradien antar-rank; AllGather menyusun ulang pecahan penuh saat dibutuhkan.',
  },
  nc3: {
    question: 'Kolektif mana yang menjadi bottleneck utama pada Expert Parallelism Mixture-of-Experts (MoE)?',
    options: ['AllToAll', 'Broadcast', 'Barrier', 'Reduce'],
    explanation: 'Mengarahkan token ke expert di GPU berbeda membutuhkan pertukaran token terpersonalisasi via AllToAll.',
  },
  sl1: {
    question: 'Direktif SLURM mana yang meminta jumlah node untuk job multi-node?',
    options: ['#SBATCH --cpus-per-task', '#SBATCH --nodes', '#SBATCH --mem', '#SBATCH --gres=gpu'],
    explanation: '`--nodes` menentukan berapa banyak node komputasi yang dialokasikan SLURM untuk job.',
  },
  sl2: {
    question: 'Mengapa job PyTorch multi-node mengatur `MASTER_ADDR` dan `MASTER_PORT` sebelum meluncurkan `torchrun` atau `srun`?',
    options: [
      'Untuk mengatur flag kompilasi kernel CUDA',
      'Agar worker rank dapat bertemu rank 0 untuk membentuk grup proses c10d',
      'Untuk menentukan token HuggingFace Hub',
      'Untuk mengalokasikan ruang scratch NVMe',
    ],
    explanation: 'Rank terdistribusi terhubung ke TCPStore di `MASTER_ADDR:MASTER_PORT` untuk bertukar alamat dan menginisialisasi NCCL.',
  },
  sl3: {
    question: 'Jika `global_batch_size` dijaga konstan dan `dp_world_size` digandakan 2x, apa yang terjadi pada `grad_accum`?',
    options: ['Menjadi dua kali lipat', 'Menjadi setengahnya', 'Menjadi empat kali lipat', 'Tetap sama'],
    explanation: 'Karena `global_batch = micro_batch * dp_world_size * grad_accum`, menggandakan DP membagi dua jumlah langkah akumulasi.',
  },
  dt1: {
    question: 'Mengapa BF16 lebih stabil daripada FP16 untuk pelatihan LLM tanpa memerlukan loss scaling?',
    options: [
      'BF16 memiliki 8 bit eksponen (rentang dinamis sama dengan FP32)',
      'BF16 memakai 32 bit di memori',
      'BF16 punya presisi mantissa lebih tinggi daripada FP32',
      'BF16 melewati backpropagation',
    ],
    explanation: 'BF16 menukar bit mantissa (7 vs 10 di FP16) demi 8 bit eksponen, menyamai rentang dinamis FP32 dan menghindari underflow/overflow FP16.',
  },
  dt2: {
    question: 'Berapa total memori tipikal per parameter untuk pelatihan mixed-precision AdamW (bobot/grad bf16 + master fp32 + m/v fp32)?',
    options: ['4 byte', '8 byte', '16 byte', '32 byte'],
    explanation: '2B (bobot bf16) + 2B (grad bf16) + 4B (master fp32) + 4B (m) + 4B (v) = 16 byte per parameter.',
  },
  dt3: {
    question: 'Pada format FP8, apa perbedaan utama antara E4M3 dan E5M2?',
    options: [
      'E4M3 lebih presisi (lebih banyak bit mantissa) untuk forward/bobot; E5M2 punya rentang lebih lebar untuk gradien',
      'E4M3 hanya integer; E5M2 bertipe float',
      'E5M2 memakai 16 bit',
      'Keduanya merupakan pengkodean yang identik',
    ],
    explanation: 'E4M3 mengutamakan presisi (3 bit mantissa) untuk aktivasi/bobot, sedangkan E5M2 mengutamakan rentang dinamis (5 bit eksponen) untuk gradien.',
  },
  mp1: {
    question: 'Mengapa Tensor Parallelism (TP) sebaiknya tetap berada di dalam satu node (mis. TP <= 8)?',
    options: [
      'PyTorch melarang TP lintas node',
      'TP membutuhkan panggilan AllReduce blocking yang sering di setiap layer, sehingga butuh bandwidth NVLink',
      'TP hanya berjalan di memori CPU',
      'TP memperbesar batch size secara eksponensial',
    ],
    explanation: 'TP menyinkronkan aktivasi berkali-kali tiap blok transformer; melintasi tautan antar-node yang lebih lambat merusak penskalaan.',
  },
  mp2: {
    question: 'Strategi paralelisme mana yang memecah parameter model, gradien, dan state optimizer di seluruh rank data-parallel tanpa membelah matmul tiap layer?',
    options: ['Pipeline Parallelism', 'ZeRO / FSDP', 'Context Parallelism', 'Expert Parallelism'],
    explanation: 'ZeRO (Stage 1/2/3) dan PyTorch FSDP memecah state di seluruh rank DP lalu meng-AllGather bobot tepat saat dibutuhkan.',
  },
  mp3: {
    question: 'Apa penyebab overhead "bubble" pada Pipeline Parallelism (PP) naif?',
    options: [
      'GPU menganggur menunggu micro-batch forward/backward dari tahap sebelah',
      'Gradient clipping gagal di rank 0',
      'Ketidakcocokan kosakata tokenizer',
      'Checkpoint dikompresi dengan gzip',
    ],
    explanation: 'Menambah jumlah micro-batch (jadwal 1F1B atau interleaved) memperkecil rasio pipeline bubble.',
  },
  tp1: {
    question: 'Metrik mana yang mengukur porsi FLOPs puncak GPU teoretis yang benar-benar tercapai oleh loop pelatihan secara end-to-end?',
    options: ['Perplexity', 'MFU (Model FLOPs Utilization)', 'BLEU', 'Swap rate'],
    explanation: 'MFU = FLOPs model per detik yang tercapai dibagi FLOPs puncak perangkat keras per detik.',
  },
  tp2: {
    question: 'Mengapa mem-padding panjang sequence atau ukuran kosakata ke kelipatan 64 atau 128 meningkatkan throughput?',
    options: [
      'Mengurangi ukuran dataset di disk',
      'Tensor Core mencapai efisiensi puncak saat dimensi matriks selaras dengan ukuran tile',
      'Mematikan sinkronisasi gradien',
      'Menghilangkan memori state optimizer',
    ],
    explanation: 'Dimensi tensor yang selaras cocok dengan bentuk tile MMA perangkat keras dan mencegah fallback kernel yang lambat.',
  },
  tp3: {
    question: 'Bagaimana Activation Checkpointing (Gradient Checkpointing) menukar komputasi demi memori?',
    options: [
      'Membuang aktivasi antara saat forward lalu menghitungnya ulang saat backward',
      'Memindahkan state optimizer ke NVMe',
      'Mengkuantisasi gradien ke int4',
      'Membuang 50% head attention',
    ],
    explanation: 'Menghitung ulang aktivasi saat backward menambah ~1 kali forward pass ekstra tetapi memangkas drastis memori aktivasi.',
  },
  hp1: {
    question: 'Mengapa linear learning-rate warmup dipakai di awal pretraining LLM?',
    options: [
      'Untuk memanaskan GPU sebelum Tensor Core bekerja',
      'Mencegah pembaruan gradien awal yang sangat besar mengganggu bobot acak awal dan estimasi variansi Adam',
      'Untuk melewati epoch data pertama',
      'Untuk mengecilkan ukuran kosakata',
    ],
    explanation: 'Langkah-langkah awal punya gradien bising/besar dan estimasi momen kedua Adam belum terkalibrasi; warmup menstabilkan optimasi awal.',
  },
  hp2: {
    question: 'Berapa batas minimum LR yang umum di akhir jadwal cosine decay untuk pretraining LLM?',
    options: ['10x max_lr', '0,1x (10%) dari max_lr', 'Sama dengan batch size', '1,0'],
    explanation: 'Banyak pelatihan LLM meluruh hingga ~10% dari puncak LR (mis. 3e-4 -> 3e-5) bukan 0 agar pembaruan akhir tetap efektif.',
  },
  hp3: {
    question: 'Mengapa weight decay umumnya dikecualikan dari gain LayerNorm/RMSNorm dan suku bias?',
    options: [
      'Menerapkan weight decay ke skala/bias normalisasi 1D dapat merusak kapasitas representasi tanpa meregulasi norma matriks',
      'PyTorch membangkitkan RuntimeError',
      'Layer normalisasi tidak memiliki gradien',
      'Hal itu menggandakan pemakaian VRAM',
    ],
    explanation: 'Praktik standar memisahkan weight decay agar hanya meregulasi matriks bobot 2D+, sementara bias dan parameter norm dibiarkan tanpa decay.',
  },
  inf1: {
    question: 'Fase inferensi LLM mana yang bersifat compute-bound vs. memory-bandwidth-bound?',
    options: [
      'Prefill bersifat compute-bound; decode autoregresif bersifat memory-bandwidth-bound',
      'Prefill bersifat memory-bound; decode bersifat compute-bound',
      'Keduanya sepenuhnya CPU-bound',
      'Keduanya disk-bound',
    ],
    explanation: 'Prefill memproses semua token prompt sekaligus (GEMM besar); decode menghasilkan 1 token/langkah per sequence, mengalirkan bobot + KV cache.',
  },
  inf2: {
    question: 'Bagaimana Grouped-Query Attention (GQA) menekan kebutuhan memori saat inferensi?',
    options: [
      'Berbagi lebih sedikit head Key/Value untuk kelompok head Query, sehingga ukuran KV cache menyusut',
      'Menghapus operasi softmax',
      'Menggandakan jumlah layer',
      'Memaksa batch size = 1',
    ],
    explanation: 'KV cache berskala linear terhadap `num_kv_heads`; GQA memotong ukuran KV cache dan pembacaan bandwidth memori secara proporsional.',
  },
  inf3: {
    question: 'Mengapa PagedAttention (vLLM) meningkatkan throughput serving secara drastis?',
    options: [
      'Menghilangkan fragmentasi memori KV-cache kontinu sehingga batch size jauh lebih besar muat di VRAM',
      'Mengganti GPU dengan CPU',
      'Mengompres bobot ke 1-bit saat dimuat',
      'Menjalankan inferensi tanpa attention',
    ],
    explanation: 'Mem-paging blok KV seperti memori virtual menghindari reservasi skenario terburuk `max_seq_len` per permintaan, memungkinkan batch kontinu lebih besar.',
  },
  dp1: {
    question: 'Variabel lingkungan mana yang memaksa kernel CUDA melaporkan error tepat pada baris penyebabnya alih-alih secara asinkron belakangan?',
    options: ['CUDA_LAUNCH_BLOCKING=1', 'OMP_NUM_THREADS=1', 'TOKENIZERS_PARALLELISM=true', 'PYTORCH_JIT=0'],
    explanation: '`CUDA_LAUNCH_BLOCKING=1` menserialisasi peluncuran kernel agar stack trace Python menunjuk operasi yang gagal secara tepat.',
  },
  dp2: {
    question: 'Apa yang terjadi jika job pelatihan terdistribusi mengalami exception tak tertangani pada hanya 1 dari 64 rank?',
    options: [
      '63 rank lainnya bisa macet (hang) tanpa batas pada kolektif NCCL berikutnya hingga timeout',
      'PyTorch otomatis memindahkan proses ke CPU',
      'NCCL melewati rank tersebut diam-diam',
      'Loss menjadi nol',
    ],
    explanation: 'Ketidakcocokan kolektif atau crash satu rank membuat peer menunggu di barrier/AllReduce sampai `TORCH_NCCL_ASYNC_ERROR_HANDLING` atau timeout aktif.',
  },
  dp3: {
    question: 'Mengapa gradient norm clipping membantu mencegah lonjakan loss (loss spikes)?',
    options: [
      'Membatasi magnitudo langkah saat batch anomali menghasilkan norma gradien ekstrem',
      'Menghapus nilai NaN dari dataset',
      'Menggandakan learning rate',
      'Mengonversi FP32 ke FP8',
    ],
    explanation: 'Menskalakan turun gradien setiap kali `||g|| > max_norm` menjaga pembaruan parameter tetap terkendali saat ledakan gradien sesaat.',
  },
  ts1: {
    question: 'Mengapa pengujian tensor GPU floating-point tidak boleh memakai kesetaraan persis `==`?',
    options: [
      'Reduksi paralel non-asosiatif dan mixed precision menimbulkan selisih pembulatan kecil',
      'Python tidak mendukung `==` pada float',
      'GPU hanya menghitung bilangan bulat',
      'PyTorch mengacak output setiap kali dibaca',
    ],
    explanation: 'Urutan reduksi berbeda antar kernel CUDA menghasilkan perbedaan ULP kecil, sehingga diperlukan `torch.testing.assert_close` / `allclose`.',
  },
  ts2: {
    question: 'Mengapa "tiny synthetic models" (sedikit layer, hidden dim kecil) sangat penting dalam CI ML engineering?',
    options: [
      'Memverifikasi pelatihan end-to-end, checkpointing, dan logika terdistribusi dalam hitungan detik di GPU/CPU kecil',
      'Mencapai skor MMLU lebih tinggi dari model 70B',
      'Menghilangkan kebutuhan unit test',
      'Membutuhkan 8x node H100',
    ],
    explanation: 'Model mini langsung menangkap bug shape, checkpoint, dan kolektif sebelum menghabiskan jam komputasi klaster yang mahal.',
  },
  ts3: {
    question: 'Pada `abs(a - b) <= atol + rtol * abs(b)`, apa fungsi `atol`?',
    options: [
      'Melindungi perbandingan di dekat nol saat `rtol * abs(b)` mendekati 0',
      'Untuk tensor besar yang melebihi VRAM',
      'Menangkap error sintaks di Python',
      'Mencegah integer overflow',
    ],
    explanation: 'Ketika `b` mendekati 0, toleransi relatif murni menjadi terlalu ketat; `atol` memberi batas bawah di sekitar nol.',
  },
  dl1_1: {
    question: 'Mengapa neural network berlapis ganda harus menggunakan fungsi aktivasi non-linear (ReLU, tanh, GELU) di hidden layer?',
    options: [
      'Komposisi layer linear murni akan runtuh menjadi satu transformasi linear tunggal',
      'Layer linear tidak dapat dikalikan sebagai matriks',
      'Aktivasi non-linear menghilangkan kebutuhan bobot',
      'GPU hanya mengeksekusi instruksi ReLU',
    ],
    explanation: 'Komposisi fungsi linear apa pun tetaplah linear, sehingga hidden layer tidak menambah daya ekspresi tanpa non-linearitas.',
  },
  dl1_2: {
    question: 'Mengapa inisialisasi bobot acak (bukan semuanya nol) wajib untuk hidden layer dengan banyak unit?',
    options: [
      'Inisialisasi serba nol menyebabkan simetri di mana tiap unit tersembunyi menghitung fitur dan gradien yang persis sama',
      'Bobot nol menimbulkan error sintaks di NumPy',
      'Bobot acak menggandakan learning rate',
      'Suku bias harus selalu bernilai 1',
    ],
    explanation: 'Memecah simetri memastikan neuron berbeda mempelajari fitur berbeda selama backpropagation.',
  },
  dl1_3: {
    question: 'Apa keunggulan utama memvektorisasi forward/backward pass atas `m` sampel latih dibanding loop `for` Python?',
    options: [
      'Operasi matriks SIMD/GPU berjalan ribuan kali lebih cepat dibanding loop Python eksplisit',
      'Vektorisasi memperkecil ukuran dataset di disk',
      'Menghilangkan fungsi biaya (cost function)',
      'Menghapus validation error secara otomatis',
    ],
    explanation: 'Operasi matriks BLAS/GPU tervektorisasi dieksekusi paralel di ribuan core tanpa overhead interpreter Python.',
  },
  dl2_1: {
    question: 'Jika model memiliki training error 1% dan dev/validation error 15% (vs. ~0,5% performa manusia), apa masalah utamanya?',
    options: ['High variance (overfitting)', 'High bias (underfitting)', 'Format test set salah', 'Learning rate menghilang'],
    explanation: 'Selisih besar antara error training dan dev menandakan high variance; regularisasi atau lebih banyak data latih dapat membantu.',
  },
  dl2_2: {
    question: 'Mengapa Batch Normalization mempercepat dan menstabilkan pelatihan jaringan dalam (deep network)?',
    options: [
      'Menormalkan pre-aktivasi layer di tiap mini-batch dan memperhalus lanskap optimasi',
      'Menghapus separuh layer jaringan',
      'Mengubah klasifikasi menjadi clustering',
      'Menghilangkan kebutuhan optimizer',
    ],
    explanation: 'Dengan menjaga distribusi aktivasi tetap terkendali dan terkondisi baik, learning rate lebih tinggi bekerja lebih andal.',
  },
  dl2_3: {
    question: 'Apa yang terjadi pada inverted dropout saat inferensi (waktu uji)?',
    options: [
      'Tidak ada unit yang dimatikan dan tidak perlu penskalaan ekstra karena aktivasi saat latih sudah dibagi `keep_prob`',
      'Setiap unit dikalikan 0',
      'Rasio dropout digandakan',
      'Bobot diinisialisasi ulang secara acak',
    ],
    explanation: 'Penskalaan `1 / keep_prob` selama training menjaga ekspektasi magnitudo aktivasi tetap sama saat pengujian.',
  },
  dl3_1: {
    question: 'Mengapa Andrew Ng menyarankan memilih metrik evaluasi angka tunggal (plus batasan satisficing opsional)?',
    options: [
      'Memungkinkan tim memeringkat dan membandingkan iterasi model secara cepat dan tanpa ambigu',
      'Menjamin akurasi 100%',
      'Menghilangkan kebutuhan dev set',
      'Mencegah overfitting pada training set',
    ],
    explanation: 'Menggabungkan metrik seperti Precision & Recall menjadi F1 (sambil membatasi latensi sebagai satisficing metric) mempercepat iterasi.',
  },
  dl3_2: {
    question: 'Apa aturan emas dalam memilih set Dev dan Test?',
    options: [
      'Set Dev dan Test harus berasal dari distribusi yang sama dengan target produksi Anda',
      'Test set harus berasal dari distribusi sintetis yang lebih mudah',
      'Dev set harus identik dengan training set',
      'Hanya 5 contoh yang dibutuhkan di Dev set',
    ],
    explanation: 'Jika dev/test berasal dari distribusi berbeda dari lalu lintas nyata, tim Anda akan mengoptimalkan target yang keliru.',
  },
  dl3_3: {
    question: 'Saat melakukan analisis error pada 100 contoh dev yang salah klasifikasi, apa yang diungkap oleh penghitungan kategori error?',
    options: [
      'Sumber error mana yang memberi potensi perbaikan terbesar untuk usaha engineering Anda',
      'Versi driver GPU yang harus diinstal',
      'Label test set yang tepat',
      'Ukuran batch minimum',
    ],
    explanation: 'Mengukur persentase error dari tiap mode kegagalan membantu memprioritaskan perbaikan berdampak tertinggi.',
  },
  dl4_1: {
    question: 'Mengapa skip (residual) connection pada ResNet memungkinkan pelatihan jaringan 100+ layer?',
    options: [
      'Menyediakan jalur gradien identitas langsung sehingga gradien mengalir mudah tanpa menghilang',
      'Menghapus seluruh konvolusi',
      'Langsung mengecilkan resolusi gambar menjadi 1x1',
      'Mengganti backpropagation dengan k-means',
    ],
    explanation: 'Mempelajari `F(x) + x` membuat pemetaan identitas mudah dan mencegah degradasi pada jaringan sangat dalam.',
  },
  dl4_2: {
    question: 'Apa tujuan utama konvolusi `1x1` (bottleneck Network-in-Network / Inception)?',
    options: [
      'Proyeksi antar-channel untuk mengurangi (atau memperluas) kedalaman/komputasi sebelum konvolusi 3x3 atau 5x5 yang mahal',
      'Memutar gambar sebesar 90 derajat',
      'Menghitung embedding teks',
      'Memperbesar lebar spasial 2x',
    ],
    explanation: 'Konvolusi `1x1` mencampur fitur lintas channel dengan murah dan memangkas FLOPs secara drastis di blok bottleneck.',
  },
  dl4_3: {
    question: 'Pada Triplet Loss untuk Pengenalan Wajah (`||f(A) - f(P)||^2 - ||f(A) - f(N)||^2 + alpha <= 0`), apa yang mencegah solusi trivial `f(x) = 0`?',
    options: [
      'Margin `alpha` memaksa jarak pemisah minimum antara pasangan positif dan negatif',
      'Menghapus gambar anchor',
      'Menggunakan 0 channel',
      'Mengatur learning rate menjadi 0',
    ],
    explanation: 'Menuntut `d(A, P) + alpha <= d(A, N)` memaksa embedding identitas berbeda terpisah minimal sebesar `alpha`.',
  },
  dl5_1: {
    question: 'Bagaimana sel GRU dan LSTM mengatasi masalah vanishing gradient pada sequence panjang dibanding RNN standar?',
    options: [
      'Jalur pembaruan sel/memori aditif yang dikendalikan gerbang update/forget menjaga gradien di banyak langkah waktu',
      'Membuang setiap token kedua',
      'Hanya memproses gambar',
      'Mengganti tanh dengan fungsi tangga',
    ],
    explanation: 'Pembaruan state aditif bergerbang menciptakan jalur mulus lintas waktu tanpa penyusutan perkalian berulang.',
  },
  dl5_2: {
    question: 'Mengapa mekanisme Attention mengungguli encoder-decoder RNN vektor tetap pada kalimat terjemahan yang panjang?',
    options: [
      'Decoder dapat memperhatikan langsung state tersembunyi sumber yang relevan alih-alih memadatkan seluruh kalimat ke satu vektor tetap',
      'Attention memakai 0 parameter',
      'Attention menghapus informasi posisi',
      'Attention berjalan tanpa softmax',
    ],
    explanation: 'Bobot attention dinamis menghilangkan bottleneck informasi satu vektor pada input panjang.',
  },
  dl5_3: {
    question: 'Pada self-attention Transformer, mengapa dot product `Q * K^T` dibagi `sqrt(d_k)` sebelum softmax?',
    options: [
      'Untuk menjaga variansi dot product di sekitar 1 agar softmax tidak jenuh menjadi gradien sangat kecil saat `d_k` besar',
      'Untuk menggandakan panjang sequence',
      'Untuk mengubah float menjadi integer',
      'Untuk mengurutkan token secara alfabetis',
    ],
    explanation: 'Tanpa penskalaan `1 / sqrt(d_k)`, nilai `d_k` besar mendorong input softmax ke area ekstrem dengan gradien mendekati nol.',
  },
  tf1: {
    question: 'Apa filosofi utama Machine Learning Engineering Open Book?',
    options: [
      'Skrip teruji lapangan, pengukuran nyata, dan debugging praktis untuk sistem LLM/VLM skala besar',
      'Murni pembuktian teoretis tanpa kode',
      'Tutorial desain web frontend',
      'Regresi linear klasik satu file CSV',
    ],
    explanation: 'Buku ini menghimpun alur kerja engineering produksi nyata dari pelatihan model seperti BLOOM-176B dan IDEFICS-80B.',
  },
  tf2: {
    question: 'Sebelum menandatangani kontrak GPU cloud multi-bulan, apa yang harus divalidasi terlebih dahulu?',
    options: [
      'Kecepatan interkoneksi, throughput penyimpanan, kesiapan SLURM/driver, dan throughput benchmark aktual',
      'Hanya harga stiker per jam per GPU',
      'Warna logo penyedia cloud',
      'Apakah root SSH dimatikan',
    ],
    explanation: 'Jaringan lambat atau node bermasalah mudah memotong utilisasi klaster hingga setengahnya, jauh melampaui selisih harga kecil.',
  },
  th1: {
    question: 'Lapisan perangkat keras mana yang biasanya membatasi paralelisme Tensor/Data intra-node vs. inter-node?',
    options: [
      'NVLink/xGMI di dalam node vs. InfiniBand/RoCE Ethernet antar-node',
      'USB-C vs. HDMI',
      'Cache L1 vs. HDD SATA',
      'Polling rate keyboard',
    ],
    explanation: 'Fabrik GPU intra-node (NVLink/xGMI) memberi bandwidth ~10x lebih tinggi dibanding fabrik NIC antar-node.',
  },
  th2: {
    question: 'Mengapa RAM CPU dan topologi PCIe/NUMA harus diperiksa bersama spesifikasi GPU?',
    options: [
      'Pemuatan data, offload checkpoint ke CPU, dan jalur GPUDirect NIC-ke-GPU bergantung pada afinitas NUMA & PCIe',
      'CPU yang merender kurva loss',
      'GPU tidak bisa berjalan tanpa partisi swap',
      'NUMA menonaktifkan CUDA',
    ],
    explanation: 'Jalur NUMA/PCIe yang tidak selaras menghambat transfer host-ke-device dan throughput dataloader.',
  },
  to1: {
    question: 'Apa peran SLURM dalam klaster pelatihan ML berskala besar?',
    options: [
      'Mengalokasikan node/GPU, menjadwalkan antrean job, dan meluncurkan rank terdistribusi secara rapi lintas host',
      'Mengompilasi kernel CUDA PTX',
      'Menokenisasi dataset HuggingFace',
      'Mengkuantisasi bobot model',
    ],
    explanation: 'SLURM mengelola sumber daya klaster, antrean job, pemeriksaan kesehatan node, dan peluncuran tugas multi-node lewat `sbatch`/`srun`.',
  },
  to2: {
    question: 'Mengapa pemeriksaan kesehatan node otomatis / skrip prolog sangat bernilai di klaster GPU multi-node?',
    options: [
      'Satu GPU yang bermasalah atau link IB yang mati dapat memperlambat atau menggantungkan seluruh job 64 node',
      'Meningkatkan clock GPU melampaui spesifikasi',
      'Mengubah pod Kubernetes menjadi job SLURM',
      'Melatih model secara otomatis',
    ],
    explanation: 'Menangkap node sakit sebelum peluncuran job menghemat berjam-jam komputasi klaster dan debugging yang terbuang.',
  },
  ttr1: {
    question: 'Apa kebiasaan paling penting saat menyelidiki lonjakan loss atau divergensi pelatihan?',
    options: [
      'Catat grad norm, norm aktivasi, indeks batch data, dan korelasikan perubahan dengan checkpoint deterministik',
      'Langsung hapus semua checkpoint',
      'Naikkan learning rate 10x',
      'Abaikan lonjakan jika pelatihan selesai',
    ],
    explanation: 'Observabilitas dan checkpoint yang dapat direproduksi memungkinkan Anda memutar ulang dan mengisolasi pemicu dari data, presisi, atau LR.',
  },
  ttr2: {
    question: 'Mengapa seeding deterministik/reproducible berguna meski reproduksibilitas bitwise persis di GPU sulit?',
    options: [
      'Membuat urutan data, inisialisasi, dan reproduksi bug lebih terprediksi antar percobaan',
      'Membuat GPU 2x lebih cepat',
      'Menghilangkan kebutuhan set validasi',
      'Mematikan dropout secara permanen',
    ],
    explanation: 'Pengambilan sampel data dan state RNG yang konsisten menyederhanakan eksperimen A/B dan debugging regresi.',
  },
  td1: {
    question: 'Apa cara tercepat mengisolasi dugaan bug multi-GPU sebelum mendebug di 64 GPU?',
    options: [
      'Mereproduksinya dengan model sintetis mini di 1–2 GPU (atau simulasi rank)',
      'Menunggu 24 jam di klaster penuh',
      'Mematikan seluruh logging',
      'Menulis ulang model dalam bahasa assembly',
    ],
    explanation: 'Reproduksi minimal beriterasi dalam hitungan detik alih-alih menunggu antrean klaster.',
  },
  td2: {
    question: 'Alat apa yang merekam timeline GPU berisi eksekusi kernel, jeda idle, dan tumpang-tindih komunikasi NCCL?',
    options: ['Nsight Systems (`nsys`) / PyTorch Profiler', 'tar', 'htop', 'curl'],
    explanation: '`nsys` dan PyTorch Profiler memvisualisasikan overhead peluncuran CPU, kernel CUDA, dan overlap komunikasi.',
  },
  tr1: {
    question: 'Mengapa kronik pelatihan LLM dan post-mortem sangat berharga bagi ML engineer?',
    options: [
      'Mendokumentasikan kegagalan hardware nyata, bottleneck penskalaan, dan pelajaran praktis yang jarang tertulis di paper',
      'Hanya mencantumkan harga ritel GPU',
      'Menggantikan dokumentasi Python',
      'Berisi bobot model pra-latih',
    ],
    explanation: 'Catatan engineering dari pelatihan terbuka skala besar mengungkap jebakan praktis seputar stabilitas, jaringan, dan operasi klaster.',
  },
  tr2: {
    question: 'Bagaimana Machine Learning Engineering Open Book didistribusikan selain dalam format Markdown?',
    options: [
      'Dibangun menjadi ebook PDF dan EPUB melalui skrip mdbook/build',
      'Hanya lewat kartu flash cetak',
      'Hanya sebagai image Docker',
      'Sebagai dump SQLite',
    ],
    explanation: 'Perkakas di `build/` mengonversi `chapters-md.txt` menjadi format HTML, PDF, dan EPUB.',
  },
  dl_fb1: {
    question: 'Apa saja 5 bagian utama yang dibahas dalam Spesialisasi Deep Learning Andrew Ng?',
    options: [
      'Neural Networks & DL, Improving DNNs, Structuring ML Projects, CNN, dan Sequence Models',
      'HTML, CSS, PHP, SQL, dan Docker',
      'Hanya Linear Regression dan K-Means',
      'Sistem Operasi dan Kompiler',
    ],
    explanation: 'Spesialisasi ini berjenjang dari fondasi neural network dan regularisasi hingga strategi proyek ML, CNN, serta sequence & attention models.',
  },
  dl_fb2: {
    question: 'Aturan apa yang membantu tim beriterasi lebih cepat saat membangun sistem deep learning di dunia nyata?',
    options: [
      'Tetapkan metrik evaluasi angka tunggal + alur train/dev/test cepat sebelum menyetel arsitektur kompleks',
      'Menunggu 6 bulan sebelum menjalankan baseline pertama',
      'Menyetel hyperparameter langsung pada test set',
      'Menghindari analisis error',
    ],
    explanation: 'Bangun baseline sederhana dengan cepat, ukur di dev set yang bersih, dan gunakan analisis error untuk mengarahkan perbaikan.',
  },
  dlh1_1: {
    question: 'Mengapa ReLU umumnya lebih dipilih daripada Sigmoid pada hidden layer jaringan dalam?',
    options: [
      'ReLU menghindari saturasi dan vanishing gradient untuk input positif serta lebih cepat dihitung',
      'ReLU menghasilkan probabilitas yang berjumlah 1',
      'Sigmoid tidak dapat diturunkan',
      'ReLU menghilangkan kebutuhan backpropagation',
    ],
    explanation: 'Turunan Sigmoid mengecil mendekati nol pada nilai ekstrem sehingga memicu vanishing gradient, sedangkan ReLU menjaga kemiringan konstan 1 untuk x > 0.',
  },
  dlh1_2: {
    question: 'Apa yang digabungkan oleh Adam dibandingkan Mini-Batch SGD biasa?',
    options: [
      'Momentum momen pertama ditambah learning rate adaptif per parameter dari kuadrat gradien',
      'Ekstraksi fitur manual',
      'Nol overhead memori',
      'Penghapusan fungsi loss',
    ],
    explanation: 'Adam melacak rata-rata bergerak gradien (momentum) sekaligus rata-rata kuadrat gradien (varians) dengan koreksi bias.',
  },
  dlh2_1: {
    question: 'Bagaimana LSTM mengatasi masalah vanishing gradient pada RNN biasa?',
    options: [
      'Dengan menjaga jalur Cell State yang diatur oleh gerbang Forget, Input, dan Output',
      'Dengan mengganti semua hidden layer dengan MaxPooling2D',
      'Dengan mematikan backpropagation lintas waktu',
      'Dengan membatasi panjang input maksimal 3 kata',
    ],
    explanation: 'Jalur aditif Cell State memungkinkan gradien mengalir melewati sekuens panjang tanpa terus-menerus dikalikan bobot kecil.',
  },
  dlh2_2: {
    question: 'Apa yang membedakan Transformer dari RNN/LSTM saat memproses kalimat?',
    options: [
      'Self-attention memodelkan hubungan berpasangan antar semua token secara paralel tanpa terhambat jarak',
      'Transformer hanya dapat membaca kata satu per satu secara berurutan',
      'Transformer tidak dapat di-pretrain',
      'Transformer hanya bekerja untuk file CSV tabular',
    ],
    explanation: 'Self-attention menghubungkan tiap token ke seluruh token lain secara langsung, memungkinkan pelatihan paralel di GPU dan konteks jarak jauh yang kuat.',
  },
  dlh3_1: {
    question: 'Dalam loop pelatihan PyTorch, mengapa kita wajib memanggil `optimizer.zero_grad()` di setiap iterasi?',
    options: [
      'Karena secara bawaan PyTorch mengakumulasi gradien ke buffer `.grad` dari iterasi sebelumnya',
      'Untuk mengembalikan bobot model ke angka acak',
      'Untuk memindahkan tensor dari GPU ke CPU',
      'Untuk mematikan autograd secara permanen',
    ],
    explanation: 'Tanpa membersihkan `.grad` tiap langkah, gradien dari batch sebelumnya akan terus dijumlahkan ke batch saat ini.',
  },
  dlh3_2: {
    question: 'Mengapa `model.eval()` dan `with torch.no_grad():` perlu dipakai saat evaluasi di PyTorch?',
    options: [
      'Untuk menonaktifkan perilaku training Dropout/BatchNorm dan tidak menyimpan graf autograd agar inferensi lebih cepat dan hemat memori',
      'Untuk menggandakan learning rate saat validasi',
      'Untuk melatih validation split',
      'Untuk mengubah tensor PyTorch menjadi model Keras',
    ],
    explanation: '`model.eval()` mengalihkan Dropout dan BatchNorm ke mode inferensi, sementara `torch.no_grad()` menghemat memori dan komputasi.',
  },
  dlh4_1: {
    question: 'Apa perbedaan utama antara Semantic Segmentation dan Instance Segmentation?',
    options: [
      'Semantic segmentation memberi label yang sama bagi semua piksel sekelas, sedangkan instance segmentation memisahkan tiap objek individual dari kelas yang sama',
      'Instance segmentation hanya menghasilkan satu label per gambar',
      'Semantic segmentation memakai bounding box bukan piksel',
      'Keduanya merupakan tugas yang identik',
    ],
    explanation: 'Instance segmentation membedakan `kucing_1` dan `kucing_2` di tingkat piksel, sementara semantic segmentation melabeli keduanya cukup sebagai `kucing`.',
  },
  dlh4_2: {
    question: 'Mengapa U-Net menambahkan skip connection antara encoder dan decoder?',
    options: [
      'Untuk mempertahankan detail tepi spasial halus yang hilang saat proses downsampling di encoder',
      'Untuk menghilangkan kebutuhan layer konvolusi',
      'Untuk mengurangi jumlah kelas output menjadi 1',
      'Untuk mengubah gambar RGB menjadi audio',
    ],
    explanation: 'Skip connection menggabungkan feature map beresolusi tinggi dari encoder dengan fitur upsampling di decoder agar batas masker tetap tajam.',
  },
  dlh5_1: {
    question: 'Mengapa kata negasi seperti "tidak" atau "not" TIDAK boleh dihapus sembarangan saat prapemrosesan analisis sentimen?',
    options: [
      'Menghapus negasi membalikkan polaritas kalimat seperti "tidak enak" menjadi "enak"',
      'Pustaka tokenizer akan error jika menemukan kata negasi',
      'Kata negasi mempercepat clock GPU',
      'Embedding tidak bisa merepresentasikan kata pendek',
    ],
    explanation: 'Sentimen sangat bergantung pada pembalik makna; daftar stopword yang terlalu agresif sering menghapus sinyal terpenting.',
  },
  dlh5_2: {
    question: 'Mengapa greedy decoding (`argmax`) sering menghasilkan teks berulang-ulang saat generasi teks?',
    options: [
      'Selalu memilih satu kata berprobabilitas tertinggi mengunci model dalam siklus pengulangan berprobabilitas tinggi',
      'Argmax memilih kata di luar kosakata secara acak',
      'Greedy decoding mengabaikan bobot model',
      'Probabilitas softmax tidak bisa melebihi 0,5',
    ],
    explanation: 'Temperature scaling, top-k, dan top-p (nucleus) sampling menambahkan variasi terkendali untuk memutus pengulangan.',
  },
  dlh6_1: {
    question: 'Mengapa Bayesian Optimization sering dipilih ketimbang Grid Search untuk pencarian hyperparameter deep learning yang mahal?',
    options: [
      'Memakai model probabilistik dari hasil percobaan sebelumnya untuk memfokuskan pencarian ke area menjanjikan dengan jauh lebih sedikit run',
      'Menguji seluruh kombinasi secara tuntas dalam nol detik',
      'Menghilangkan kebutuhan validation set',
      'Hanya menyetel batch size',
    ],
    explanation: 'Grid Search membengkak eksponensial seiring jumlah parameter, sedangkan Bayesian Optimization menyeimbangkan eksplorasi dan eksploitasi secara efisien.',
  },
  dlh6_2: {
    question: 'Mengapa `StandardScaler().fit_transform()` wajib di-fit HANYA pada data latih (bukan gabungan train + test)?',
    options: [
      'Melakukan fit pada statistik test set membocorkan distribusi data uji ke pelatihan (data leakage) sehingga skor evaluasi terlalu optimistis',
      'Test set tidak berisi angka numerik',
      'StandardScaler akan error jika diberi array uji',
      'Untuk sengaja menurunkan akurasi latih',
    ],
    explanation: 'Mencegah kebocoran data mengharuskan statistik skala dihitung murni dari data latih lalu diterapkan ke val/test lewat `.transform()`.',
  },
  cv1_1: {
    question: 'Mengapa True Negative (TN) TIDAK dipakai dalam evaluasi deteksi objek?',
    options: [
      'Karena jumlah area kotak latar belakang kosong yang mungkin ada di sebuah gambar tak terhingga dan tidak terdefinisi',
      'Karena detektor objek tidak pernah melewatkan objek',
      'Karena IoU bisa bernilai negatif',
      'Karena YOLO tidak memprediksi label kelas',
    ],
    explanation: 'Berbeda dengan klasifikasi citra utuh, tidak ada jumlah pasti kandidat kotak latar belakang untuk dihitung sebagai True Negative.',
  },
  cv1_2: {
    question: 'Model A memiliki mAP50 = 0,92 dan mAP50-95 = 0,55. Model B memiliki mAP50 = 0,88 dan mAP50-95 = 0,68. Mana yang lebih cocok untuk grasping robot, dan mengapa?',
    options: [
      'Model B — mAP50-95 lebih tinggi membuktikan kotak lokalisasinya jauh lebih pas pada threshold IoU ketat (0,50–0,95)',
      'Model A — mAP50 selalu satu-satunya metrik penting untuk gripper',
      'Keduanya sama karena mAP mengabaikan koordinat kotak',
      'Tidak keduanya — grasping hanya memakai True Negative',
    ],
    explanation: 'Gripper robot butuh titik koordinat yang presisi; mAP50 tinggi tetapi mAP50-95 rendah menandakan kotak terlalu longgar sehingga grasp mudah meleset.',
  },
  cv1_3: {
    question: 'mAP total mencapai 0,85, tetapi robot sering gagal mengambil ring logam. Apa yang harus Anda periksa PERTAMA KALI?',
    options: [
      'AP per kelas (`m.box.maps`) dan confusion matrix untuk mengecek apakah kelas lemah/minoritas tertutup oleh nilai rata-rata',
      'Hapus validation set lalu langsung deploy',
      'Naikkan batch size menjadi 256',
      'Ubah presisi model menjadi FP64',
    ],
    explanation: 'Nilai rata-rata mAP total sering menyembunyikan performa kelas minoritas yang buruk.',
  },
  cv2_1: {
    question: 'Sebuah detektor memerlukan 2 ms preprocess, 19 ms inference, dan 4 ms NMS per frame. Berapa FPS end-to-end sebenarnya?',
    options: ['40 FPS (1000 / 25 ms)', '52,6 FPS (1000 / 19 ms)', '25 FPS', '250 FPS'],
    explanation: 'Latency end-to-end menjumlahkan preprocess + inference + NMS = 25 ms, sehingga FPS = 1000 / 25 = 40 FPS.',
  },
  cv2_2: {
    question: 'Mengapa `model.val()` di Ultralytics memakai `conf=0.001` sedangkan saat deployment di robot dipakai threshold lebih tinggi (mis. 0,45)?',
    options: [
      '`conf` rendah membentuk kurva Precision–Recall lengkap untuk menghitung AP/mAP, sedangkan deployment memilih satu titik kerja (seperti puncak F1)',
      'Ultralytics mengabaikan parameter `conf` saat validasi',
      'Memakai `conf=0.001` membuat robot bergerak lebih cepat',
      'Deployment selalu wajib memakai `conf=0.99`',
    ],
    explanation: 'AP adalah luas di bawah seluruh kurva PR; pemilihan threshold operasional dilakukan terpisah sesuai kebutuhan tugas robot.',
  },
  cv2_3: {
    question: 'Mengapa benchmark inferensi harus melakukan warm-up 10–20 iterasi, memakai `batch=1`, dan melaporkan latency `p95`?',
    options: [
      'Untuk membuang overhead inisialisasi GPU, menyamai kondisi frame tunggal di robot, serta menangkap lonjakan latency ekor yang tersembunyi di rata-rata',
      'Untuk membesarkan angka FPS di slide presentasi',
      'Karena GPU tidak bisa menjalankan `batch=1`',
      'Untuk melewati tahap NMS',
    ],
    explanation: 'Benchmark yang adil meniru kondisi nyata di robot dan menjamin konsistensi batas waktu real-time lewat p95.',
  },
  cv3_1: {
    question: 'Val loss mulai naik sejak epoch 60 sementara train loss terus turun. Apa diagnosisnya dan dua tindakan yang tepat?',
    options: [
      'Overfitting — aktifkan Early Stopping (`patience` + `best.pt`) dan perkuat augmentasi realistis atau tambah data kondisi operasi nyata',
      'Underfitting — latih 500 epoch lagi tanpa perubahan',
      'Model sudah pas — langsung deploy bobot epoch terakhir',
      'Bottleneck hardware — turunkan batch size menjadi 1 saat pelatihan',
    ],
    explanation: 'Celah train loss dan val loss yang melebar adalah tanda klasik overfitting; atasi dengan early stopping, augmentasi, data baru, atau model lebih kecil.',
  },
  cv3_2: {
    question: 'Mengapa detektor objek YOLO standar TIDAK memakai Dropout pada lapisan konvolusi?',
    options: [
      'Layer konvolusi sudah berbagi bobot, piksel tetangga saling berkorelasi (menambal aktivasi yang dimatikan), dan Dropout mengganggu statistik BatchNorm',
      'PyTorch tidak mendukung Dropout di GPU',
      'Model YOLO tidak mungkin overfitting',
      'Dropout hanya untuk model audio',
    ],
    explanation: 'YOLO untuk deteksi objek mengandalkan augmentasi data, weight decay, dan early stopping ketimbang dropout di layer konvolusi.',
  },
  cv3_3: {
    question: 'Saat melakukan analisis error, mengapa kita wajib mengubah HANYA SATU hal per run baru?',
    options: [
      'Mengubah beberapa hal sekaligus membuat kita tidak tahu perubahan mana yang benar-benar membantu atau merusak performa',
      'Ultralytics hanya menerima satu hyperparameter per file konfigurasi',
      'GPU menjadi terlalu panas jika dua pengaturan berubah',
      'Mengubah dua hal menggandakan jumlah kelas',
    ],
    explanation: 'Eksperimen terkendali dengan satu perubahan per run memastikan evaluasi dampak kausal yang akurat.',
  },
  cv4_1: {
    question: 'Kasus 1 (Wildan): Tidak ada celah train–val loss, tetapi plastik dan kaleng sering tertukar di confusion matrix setelah `hsv_h` disetel maksimal. Diagnosis & tindakan?',
    options: [
      'Augmentasi warna berlebihan menghapus petunjuk warna — kecilkan `hsv_h` ke nilai wajar',
      'Overfitting — aktifkan early stopping',
      'Underfitting — tambah jumlah epoch',
      'Class imbalance — oversampling kaleng',
    ],
    explanation: 'Pengacakan hue ekstrem membuat botol biru menjadi oranye dan kaleng oranye menjadi biru sehingga menghilangkan fitur pembeda utamanya.',
  },
  cv4_2: {
    question: 'Kasus 2 (Cris): Recall test set siang 0,84, tetapi recall di robot saat lampu sore redup turun ke 0,41 (0 dari 900 foto latih diambil saat redup). Tindakan terbaik?',
    options: [
      'Tambah foto kondisi redup dan augmentasi kecerahan (`hsv_v`) untuk mengatasi ketidaksesuaian data',
      'Turunkan confidence threshold ke 0,15 tanpa menambah data',
      'Ganti ke model lebih kecil agar tidak overfitting',
      'Lanjut deployment karena mAP test set sudah 0,72',
    ],
    explanation: 'Menurunkan threshold saja membuat precision anjlok ke 0,52 karena bayangan terdeteksi; model membutuhkan data redup dan augmentasi `hsv_v`.',
  },
  cv4_3: {
    question: 'Kasus 3 (Dika): Precision 0,58, Recall 0,82, dan audit 40 FP menemukan 23 ternyata objek nyata yang lupa dilabeli di ground truth. Tindakan terbaik?',
    options: [
      'Audit dan perbaiki seluruh anotasi yang terlewat, lalu latih ulang',
      'Ganti dari YOLOv8n ke YOLOv8s',
      'Naikkan confidence threshold ke 0,85',
      'Tambahkan augmentasi mosaic lebih kuat',
    ],
    explanation: 'Metrik hanya sebaik ground truth-nya; memperbaiki label yang bolong menaikkan precision bersih dari 0,58 menjadi 0,86.',
  },
  cv4_4: {
    question: 'Kasus 4 (Jemima): mAP50-95 validasi 0,70 dan puncak kurva F1 di `conf=0,45`, tetapi robot dipasang `conf=0,85` sehingga Precision 0,97 dan Recall 0,48. Tindakan terbaik?',
    options: [
      'Turunkan confidence threshold deployment ke ~0,45 (tanpa perlu melatih ulang)',
      'Latih ulang selama 100 epoch tambahan',
      'Lakukan oversampling kedua kelas',
      'Tambahkan dropout lebih besar',
    ],
    explanation: 'Bobot model sudah sehat; menyetel `conf` ke puncak F1 mengangkat recall menjadi 0,86 sambil mempertahankan precision di 0,90.',
  },
  cv4_5: {
    question: 'Kasus 5 (Nadia): AP objek kecil 0,21 (besar 0,78) pada `imgsz=320`, sementara Jetson berjalan 90 FPS (target ≥ 30 FPS). Tindakan terbaik?',
    options: [
      'Naikkan resolusi input `imgsz` dari 320 ke 640, memanfaatkan sisa ruang FPS untuk memulihkan piksel objek kecil',
      'Pertahankan `imgsz=320` dan ganti ke YOLOv8s',
      'Aktifkan early stopping',
      'Tambah epoch pelatihan di `imgsz=320`',
    ],
    explanation: 'Pada 320px, kaleng menyusut menjadi ±12px; menaikkan `imgsz` ke 640 memulihkan detail visual (AP kecil 0,21 → 0,58) dengan FPS 40 (masih di atas target 30).',
  },
  dlh_fb1: {
    question: 'Pasangan fungsi aktivasi output dan loss function manakah yang standar untuk klasifikasi multi-kelas?',
    options: [
      'Output Softmax dengan Categorical (atau Sparse Categorical) Cross-Entropy',
      'Output ReLU dengan Mean Squared Error',
      'Output Sigmoid dengan Hinge Loss',
      'Output Linear dengan Binary Cross-Entropy',
    ],
    explanation: 'Softmax mengubah logit menjadi distribusi probabilitas yang berjumlah 1 lintas kelas dan berpasangan alami dengan Cross-Entropy.',
  },
  cv_fb1: {
    question: 'Apa alur kerja rekayasa tiga tahap dalam mengevaluasi dan memperbaiki detektor objek?',
    options: [
      'Ukur (metrik & kecepatan) → Diagnosis (overfitting, imbalance, FP/FN) → Perbaiki (satu perubahan terkendali per run)',
      'Tebak → Latih ulang acak → Deploy tanpa pengujian',
      'Kumpulkan test set → Latih pada test set → Laporkan akurasi',
      'Maksimalkan FPS hingga 200 tanpa peduli recall',
    ],
    explanation: 'Evaluasi disiplin mengubah angka metrik dan inspeksi error menjadi perbaikan satu variabel yang terukur.',
  },
}
