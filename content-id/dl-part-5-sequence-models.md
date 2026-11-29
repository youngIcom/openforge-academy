# Bagian 5: Sequence Models (RNN, LSTM & Attention)

Ini adalah kursus kelima dan terakhir dari spesialisasi deep learning di [Coursera](https://www.coursera.org/specializations/deep-learning) yang diselenggarakan oleh [deeplearning.ai](http://deeplearning.ai/). Kursus ini diajarkan oleh Andrew Ng.

# Koleksi Catatan Kursus Andrew Ng
* [**Bagian-1 Neural Networks dan Deep Learning**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-1-neural-network-deep-learning.md)
* [**Bagian-2 : Meningkatkan Deep Neural Networks: Hyperparameter tuning, Regularization dan Optimization**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-2-improving-deep-learning-network.md)
* [**Bagian-3: Menyusun Proyek Machine Learning**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-3-structuring-ml-projects.md)
* [**Bagian-4 : Convolutional Neural Networks**](https://github.com/ashishpatel26/Andrew-NG-Notes/blob/master/andrewng-p-4-convolutional-neural-network.md)
* [**Bagian-5 : Sequence Models**](https://www.kaggle.com/ashishpatel26/andrewng-p-5-sequence-models)

## Daftar Isi
* [Bagian 5: Sequence Models (RNN, LSTM & Attention)](#bagian-5-sequence-models-rnn-lstm--attention)
   * [Daftar Isi](#daftar-isi)
   * [Ringkasan Kursus](#ringkasan-kursus)
   * [Recurrent Neural Networks](#recurrent-neural-networks)
      * [Mengapa Sequence Models](#mengapa-sequence-models)
      * [Notasi](#notasi)
      * [Model Recurrent Neural Network](#model-recurrent-neural-network)
      * [Backpropagation Through Time](#backpropagation-through-time)
      * [Berbagai Jenis RNN](#berbagai-jenis-rnn)
      * [Language Model dan Generasi Sekuens](#language-model-dan-generasi-sekuens)
      * [Sampling Sekuens Baru](#sampling-sekuens-baru)
      * [Vanishing Gradients pada RNN](#vanishing-gradients-pada-rnn)
      * [Gated Recurrent Unit (GRU)](#gated-recurrent-unit-gru)
      * [Long Short Term Memory (LSTM)](#long-short-term-memory-lstm)
      * [Bidirectional RNN](#bidirectional-rnn)
      * [Deep RNN](#deep-rnn)
      * [Backpropagation pada RNN](#backpropagation-pada-rnn)
   * [Natural Language Processing &amp; Word Embeddings](#natural-language-processing--word-embeddings)
      * [Pengenalan Word Embeddings](#pengenalan-word-embeddings)
         * [Representasi Kata](#representasi-kata)
         * [Menggunakan Word Embeddings](#menggunakan-word-embeddings)
         * [Sifat-sifat Word Embeddings](#sifat-sifat-word-embeddings)
         * [Matriks Embedding](#matriks-embedding)
      * [Mempelajari Word Embeddings: Word2Vec &amp; GloVe](#mempelajari-word-embeddings-word2vec--glove)
         * [Mempelajari Word Embeddings](#mempelajari-word-embeddings)
         * [Word2Vec](#word2vec)
         * [Negative Sampling](#negative-sampling)
         * [Vektor Kata GloVe](#vektor-kata-glove)
      * [Aplikasi Menggunakan Word Embeddings](#aplikasi-menggunakan-word-embeddings)
         * [Klasifikasi Sentimen](#klasifikasi-sentimen)
         * [Debiasing Word Embeddings](#debiasing-word-embeddings)
   * [Sequence Models &amp; Mekanisme Attention](#sequence-models--mekanisme-attention)
      * [Berbagai Arsitektur Sequence-to-Sequence](#berbagai-arsitektur-sequence-to-sequence)
         * [Model Dasar](#model-dasar)
         * [Memilih Kalimat yang Paling Mungkin](#memilih-kalimat-yang-paling-mungkin)
         * [Beam Search](#beam-search)
         * [Penyempurnaan pada Beam Search](#penyempurnaan-pada-beam-search)
         * [Analisis Error pada Beam Search](#analisis-error-pada-beam-search)
         * [BLEU Score](#bleu-score)
         * [Intuisi Model Attention](#intuisi-model-attention)
         * [Model Attention](#model-attention)
      * [Pengenalan Ucapan - Data Audio](#pengenalan-ucapan---data-audio)
         * [Pengenalan Ucapan (Speech Recognition)](#pengenalan-ucapan-speech-recognition)
         * [Deteksi Trigger Word](#deteksi-trigger-word)
   * [Tambahan](#tambahan)
      * [Model Attention Penerjemahan Mesin (Dari Notebook)](#model-attention-penerjemahan-mesin-dari-notebook)


## Ringkasan Kursus
Berikut adalah ringkasan kursus sebagaimana tercantum pada [tautan](https://www.coursera.org/learn/nlp-sequence-models) kursus:

> Kursus ini akan mengajarkan Anda cara membangun model untuk bahasa alami, audio, dan data sekuensial lainnya. Berkat deep learning, algoritma sekuens bekerja jauh lebih baik dibandingkan dua tahun lalu, dan hal ini memungkinkan berbagai aplikasi menarik dalam pengenalan ucapan, sintesis musik, chatbot, penerjemahan mesin, pemahaman bahasa alami, dan banyak lagi. 
>
> Anda akan:
> - Memahami cara membangun dan melatih Recurrent Neural Networks (RNN), serta varian yang umum digunakan seperti GRU dan LSTM.
> - Mampu menerapkan sequence models pada masalah bahasa alami, termasuk sintesis teks. 
> - Mampu menerapkan sequence models pada aplikasi audio, termasuk pengenalan ucapan dan sintesis musik.
>
> Ini adalah kursus kelima dan terakhir dari Spesialisasi Deep Learning.



## Recurrent Neural Networks

> Pelajari tentang recurrent neural networks. Jenis model ini telah terbukti bekerja sangat baik pada data temporal. Model ini memiliki beberapa varian termasuk LSTM, GRU, dan Bidirectional RNN, yang akan Anda pelajari di bagian ini.

### Mengapa Sequence Models
- Sequence Models seperti RNN dan LSTM telah sangat mengubah pembelajaran pada data sekuens dalam beberapa tahun terakhir.
- Contoh data sekuens dalam aplikasi:
  - Pengenalan ucapan (**sequence to sequence**):
    - X: sekuens gelombang suara
    - Y: sekuens teks
  - Generasi musik (**one to sequence**):
    - X: tidak ada atau sebuah bilangan bulat
    - Y: sekuens gelombang suara
  - Klasifikasi sentimen (**sequence to one**):
    - X: sekuens teks
    - Y: peringkat bilangan bulat dari satu hingga lima
  - Analisis sekuens DNA (**sequence to sequence**):
    - X: sekuens DNA
    - Y: Label DNA
  - Penerjemahan mesin (**sequence to sequence**):
    - X: sekuens teks (dalam satu bahasa)
    - Y: sekuens teks (dalam bahasa lain)
  - Pengenalan aktivitas video (**sequence to one**):
    - X: frame video
    - Y: label (aktivitas)
  - Named entity recognition (**sequence to sequence**):
    - X: sekuens teks
    - Y: sekuens label
    - Dapat digunakan oleh mesin pencari untuk mengindeks berbagai jenis kata di dalam sebuah teks.
- Semua masalah ini dengan input dan output yang berbeda (berupa sekuens ataupun bukan) dapat ditangani sebagai supervised learning dengan data berlabel X, Y sebagai training set.

### Notasi
- Di bagian ini kita akan membahas notasi yang akan digunakan sepanjang kursus.
- **Contoh motivasi**:
  - Contoh named entity recognition:
    - X: "Harry Potter and Hermoine Granger invented a new spell."
    - Y:   1   1   0   1   1   0   0   0   0
    - Kedua elemen memiliki panjang 9. 1 berarti kata tersebut adalah nama, sedangkan 0 berarti bukan nama.
- Kita akan mengindeks elemen pertama dari x dengan x<sup><1></sup>, elemen kedua x<sup><2></sup> dan seterusnya.
  - x<sup><1></sup> = Harry
  - x<sup><2></sup> = Potter
- Demikian pula, kita akan mengindeks elemen pertama dari y dengan y<sup><1></sup>, elemen kedua y<sup><2></sup> dan seterusnya.
  - y<sup><1></sup> = 1
  - y<sup><2></sup> = 1

- T<sub>x</sub> adalah ukuran dari sekuens input dan T<sub>y</sub> adalah ukuran dari sekuens output.
  
  - T<sub>x</sub> = T<sub>y</sub> = 9 pada contoh terakhir meskipun keduanya bisa berbeda pada masalah lain.
- x<sup>(i)\<t></sup> adalah elemen ke-t dari sekuens vektor input ke-i. Demikian pula y<sup>(i)\<t></sup> berarti elemen ke-t pada sekuens output dari contoh pelatihan ke-i.
- T<sub>x</sub><sup>(i)</sup> adalah panjang sekuens input untuk contoh pelatihan ke-i. Nilainya dapat berbeda antar contoh. Begitu juga T<sub>y</sub><sup>(i)</sup> akan menjadi panjang sekuens output pada contoh pelatihan ke-i.

- **Merepresentasikan kata**:
    - Sekarang kita akan bekerja dalam kursus ini dengan **NLP** yang merupakan singkatan dari natural language processing (pemrosesan bahasa alami). Salah satu tantangan NLP adalah bagaimana kita merepresentasikan sebuah kata?

    1. Kita memerlukan daftar **vocabulary** (kosakata) yang berisi semua kata dalam himpunan target kita.
        - Contoh:
            - [a ... And   ... Harry ... Potter ... Zulu]
            - Setiap kata akan memiliki indeks unik yang dapat merepresentasikannya.
            - Pengurutan di sini dilakukan secara alfabetis.
        - Ukuran vocabulary dalam aplikasi modern berkisar antara 30.000 hingga 50.000. 100.000 bukanlah hal yang jarang. Beberapa perusahaan besar bahkan menggunakan hingga satu juta kata.
        - Untuk membangun daftar vocabulary, Anda dapat membaca seluruh teks yang dimiliki dan mengambil m kata yang paling sering muncul, atau mencari secara online daftar m kata yang paling sering muncul.
    2. Buat sekuens **one-hot encoding** untuk setiap kata di dataset Anda berdasarkan vocabulary yang telah dibuat.
        - Saat melakukan konversi, bagaimana jika kita menemukan kata yang tidak ada di dalam kamus Anda?
        - Kita dapat menambahkan sebuah token ke dalam vocabulary dengan nama `<UNK>` yang berarti unknown text (teks tidak dikenal) dan menggunakan indeksnya untuk vektor one-hot Anda.
    - Contoh lengkap:   
        ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//01.png)

- Tujuannya adalah, dengan representasi x ini, mempelajari pemetaan menggunakan sequence model menuju target output y sebagai masalah supervised learning.

### Model Recurrent Neural Network
- Mengapa tidak menggunakan jaringan saraf standar untuk tugas sekuens? Ada dua masalah:
  - Input dan output dapat memiliki panjang yang berbeda pada contoh yang berbeda.
    - Hal ini bisa diselesaikan pada NN biasa dengan melakukan padding hingga panjang maksimum, tetapi itu bukan solusi yang baik.
  - Tidak berbagi fitur (feature sharing) yang dipelajari di berbagai posisi teks/sekuens.
    - Menggunakan feature sharing seperti pada CNN dapat mengurangi jumlah parameter dalam model Anda secara signifikan. Itulah yang akan kita lakukan pada RNN.
- Recurrent neural network tidak memiliki kedua masalah yang disebutkan di atas.
- Mari kita bangun sebuah RNN yang menyelesaikan tugas **named entity recognition**:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//02.png)
  - Pada masalah ini T<sub>x</sub> = T<sub>y</sub>. Pada masalah lain di mana keduanya tidak sama, arsitektur RNN dapat berbeda.
  - a<sup><0></sup> biasanya diinisialisasi dengan nilai nol, namun pada beberapa kasus lain ada juga yang menginisialisasinya secara acak.
  - Terdapat tiga matriks bobot di sini: W<sub>ax</sub>, W<sub>aa</sub>, dan W<sub>ya</sub> dengan ukuran (shape):
    - W<sub>ax</sub>: (NoOfHiddenNeurons, n<sub>x</sub>)
    - W<sub>aa</sub>: (NoOfHiddenNeurons, NoOfHiddenNeurons)
    - W<sub>ya</sub>: (n<sub>y</sub>, NoOfHiddenNeurons)
- Matriks bobot W<sub>aa</sub> adalah memori yang berusaha dipertahankan oleh RNN dari lapisan-lapisan sebelumnya.
- Banyak makalah dan buku menuliskan arsitektur yang sama dengan cara seperti ini:  
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//03.png)
  - Gambar tersebut lebih sulit diinterpretasikan. Lebih mudah untuk membentangkannya menjadi versi unrolled (terbentang).
- Pada arsitektur RNN yang dibahas, output saat ini y&#770;<sup>\<t></sup> bergantung pada input dan aktivasi sebelumnya.
- Mari kita lihat contoh berikut: 'He Said, "Teddy Roosevelt was a great president"'. Pada contoh ini Teddy adalah nama orang, namun kita mengetahuinya dari kata **president** yang muncul setelah Teddy, bukan dari **He** dan **said** yang berada sebelumnya.
- Jadi keterbatasan dari arsitektur yang dibahas adalah ia tidak dapat belajar dari elemen yang muncul lebih akhir dalam sekuens. Untuk mengatasi masalah ini, nanti kita akan membahas **Bidirectional RNN** (BRNN).
- Sekarang mari kita bahas persamaan forward propagation pada arsitektur yang dibahas:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//04.png)
  - Fungsi aktivasi untuk a biasanya adalah tanh atau ReLU, sedangkan untuk y bergantung pada tugas Anda dengan memilih fungsi aktivasi seperti sigmoid atau softmax. Pada tugas named entity recognition kita akan menggunakan sigmoid karena hanya memiliki dua kelas.
- Untuk membantu kita mengembangkan arsitektur RNN yang kompleks, persamaan terakhir perlu disederhanakan sedikit.
- **Notasi RNN yang disederhanakan**:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//05.png)
  - w<sub>a</sub> adalah w<sub>aa</sub> dan w<sub>ax</sub> yang ditumpuk secara horizontal.
  - [a<sup>\<t-1></sup>, x<sup>\<t></sup>] adalah a<sup>\<t-1></sup> dan x<sup>\<t></sup> yang ditumpuk secara vertikal.
  - Bentuk (shape) w<sub>a</sub>: (NoOfHiddenNeurons, NoOfHiddenNeurons + n<sub>x</sub>)
  - Bentuk (shape) [a<sup>\<t-1></sup>, x<sup>\<t></sup>]: (NoOfHiddenNeurons + n<sub>x</sub>, 1)

### Backpropagation Through Time
- Mari kita lihat cara kerja backpropagation pada arsitektur RNN.
- Biasanya framework deep learning melakukan backpropagation secara otomatis untuk Anda. Namun, sangat berguna untuk mengetahui cara kerjanya di dalam RNN.
- Berikut adalah grafnya:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//06.png)
  - Di mana w<sub>a</sub>, b<sub>a</sub>, w<sub>y</sub>, dan b<sub>y</sub> dibagikan (shared) di setiap elemen dalam sebuah sekuens.
- Kita akan menggunakan fungsi cross-entropy loss:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//07.png)
  - Di mana persamaan pertama adalah loss untuk satu elemen contoh dan loss untuk keseluruhan sekuens diberikan oleh penjumlahan atas semua loss satu elemen yang dihitung.
- Graf dengan loss:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//08.png)
- Backpropagation di sini disebut **backpropagation through time** (BPTT) karena kita meneruskan aktivasi `a` dari satu elemen sekuens ke elemen lain seolah-olah bergerak mundur dalam waktu.

### Berbagai Jenis RNN
- Sejauh ini kita baru melihat satu arsitektur RNN di mana T<sub>x</sub> sama dengan T<sub>y</sub>. Pada beberapa masalah lain, keduanya mungkin tidak sama sehingga kita memerlukan arsitektur yang berbeda.
- Gagasan di bagian ini terinspirasi oleh [blog](http://karpathy.github.io/2015/05/21/rnn-effectiveness/) Andrej Karpathy. Terutama gambar ini memuat semua jenisnya:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//09.jpg)
- Arsitektur yang kita jelaskan sebelumnya disebut **Many to Many**.
- Pada masalah analisis sentimen, X adalah teks sedangkan Y adalah bilangan bulat yang berkisar dari 1 hingga 5. Arsitektur RNN untuk itu adalah **Many to One** seperti pada gambar Andrej Karpathy.   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//10.png)
- Salah satu aplikasi arsitektur **One to Many** adalah generasi musik.  
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//11.png)
  - Perhatikan bahwa mulai lapisan kedua dan seterusnya kita memasukkan kembali output yang dihasilkan ke dalam jaringan.
- Terdapat arsitektur menarik lainnya dalam kategori **Many To Many**. Pada aplikasi seperti penerjemahan mesin, panjang sekuens input dan output umumnya berbeda. Jadi arsitektur _Many To Many_ alternatif yang cocok untuk penerjemahan adalah sebagai berikut:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//12.png)
  - Terdapat bagian encoder dan decoder pada arsitektur ini. Encoder mengodekan sekuens input ke dalam satu matriks dan memberikannya ke decoder untuk menghasilkan output. Encoder dan decoder memiliki matriks bobot yang berbeda.
- Ringkasan jenis-jenis RNN:   
   ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//12_different_types_of_rnn.jpg)
- Ada satu arsitektur lain yaitu arsitektur **attention** yang akan kita bahas pada bab 3.


### Language Model dan Generasi Sekuens
- RNN bekerja sangat baik dalam masalah language model. Di bagian ini, kita akan membangun sebuah language model menggunakan RNN.
- **Apa itu language model?**
  - Katakanlah kita sedang menyelesaikan masalah pengenalan ucapan dan seseorang mengucapkan kalimat yang dapat diinterpretasikan menjadi dua kalimat:
    - The apple and **pair** salad
    - The apple and **pear** salad
  - **Pair** dan **pear** terdengar persis sama, jadi bagaimana aplikasi pengenalan ucapan memilih di antara keduanya?
  - Di sinilah language model berperan. Model ini memberikan probabilitas untuk kedua kalimat tersebut dan aplikasi memutuskan pilihan terbaik berdasarkan probabilitas ini.
- Tugas dari language model adalah memberikan probabilitas dari suatu sekuens kata tertentu.
- **Bagaimana cara membangun language model dengan RNN?**
  - Hal pertama adalah mendapatkan **training set**: sebuah korpus teks besar dalam bahasa target.
  - Lalu lakukan tokenisasi pada training set ini dengan mendapatkan vocabulary-nya dan mengubah setiap kata menjadi one-hot vector.
  - Tambahkan token akhir kalimat `<EOS>` ke dalam vocabulary dan sertakan pada setiap kalimat yang telah dikonversi. Gunakan juga token `<UNK>` untuk kata-kata yang tidak dikenal.
- Diberikan kalimat "Cats average 15 hours of sleep a day. `<EOS>`"
  - Pada waktu pelatihan kita akan menggunakan skema ini:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//13.png)
  - Fungsi loss didefinisikan oleh cross-entropy loss:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//14.png)
    - `i` adalah untuk semua elemen dalam korpus, `t` - untuk semua timestep.
- Untuk menggunakan model ini:
  1. Untuk memprediksi peluang **kata berikutnya**, kita memasukkan kalimat ke RNN lalu mengambil vektor y<sup>^\<t></sup> terakhir dan mengurutkannya berdasarkan probabilitas maksimum.
  2. Untuk mengambil **probabilitas sebuah kalimat**, kita menghitung ini:
      - p(y<sup><1></sup>, y<sup><2></sup>, y<sup><3></sup>) = p(y<sup><1></sup>) * p(y<sup><2></sup> | y<sup><1></sup>) * p(y<sup><3></sup> | y<sup><1></sup>, y<sup><2></sup>)
      - Ini pada dasarnya memasukkan kalimat ke dalam RNN dan mengalikan probabilitas-probabilitas (output) tersebut.

### Sampling Sekuens Baru
- Setelah sequence model dilatih sebagai language model, untuk memeriksa apa yang telah dipelajari model, Anda dapat menerapkannya untuk melakukan sampling sekuens baru.
- Mari kita lihat langkah-langkah bagaimana kita dapat melakukan sampling sekuens baru dari language model sekuens yang telah dilatih:
  1. Diberikan model berikut:   
     ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//15.png)
  2. Pertama kita masukkan a<sup><0></sup> = vektor nol, dan x<sup><1></sup> = vektor nol.
  3. Lalu kita memilih prediksi secara acak dari distribusi yang diperoleh melalui y&#770;<sup><1></sup>. Misalnya kata "The".
     - Di numpy hal ini dapat diimplementasikan menggunakan: `numpy.random.choice(...)`
     - Di baris inilah Anda mendapatkan awal kalimat yang acak setiap kali menjalankan sampling sekuens baru.
  4. Kita meneruskan kata terakhir yang diprediksi bersama nilai a<sup><1></sup> yang telah dihitung.
  5. Kita terus melakukan langkah 3 & 4 untuk panjang tertentu atau hingga kita mendapatkan token `<EOS>`.
  6. Anda dapat menolak token `<UNK>` apa pun jika Anda tidak ingin menemukannya di dalam output Anda.
- Sejauh ini kita telah membangun word-level language model. Mungkin juga untuk mengimplementasikan **character-level** language model (berbasis karakter).
- Pada character-level language model, vocabulary akan berisi `[a-zA-Z0-9]`, tanda baca, karakter khusus, dan kemungkinan token `<EOS>`.
- Character-level language model memiliki beberapa kelebihan dan kekurangan dibandingkan word-level language model:
  - Kelebihan:
    1. Tidak akan ada token `<UNK>` - model dapat membentuk kata apa saja.
  - Kekurangan:
    1. Kelemahan utamanya adalah Anda berakhir dengan sekuens yang jauh lebih panjang. 
    2. Character-level language model tidak sebaik word-level language model dalam menangkap ketergantungan jarak jauh (long-range dependencies) tentang bagaimana bagian awal kalimat memengaruhi bagian akhir kalimat.
    3. Juga lebih mahal secara komputasi dan lebih sulit dilatih.
- Tren yang dilihat Andrew di NLP adalah bahwa sebagian besar masih menggunakan word-level language model, tetapi seiring komputer menjadi semakin cepat, semakin banyak aplikasi di mana orang-orang—setidaknya pada beberapa kasus khusus—mulai melirik lebih banyak model character-level. Selain itu, model ini digunakan dalam aplikasi khusus di mana Anda mungkin perlu sering menangani kata-kata yang tidak dikenal atau kata di luar vocabulary. Atau juga digunakan dalam aplikasi yang lebih spesifik di mana Anda memiliki vocabulary yang lebih khusus.

### Vanishing Gradients pada RNN
- Salah satu masalah pada RNN naif (sederhana) adalah mereka mengalami masalah **vanishing gradient**.

- Sebuah RNN yang memproses data sekuens dengan ukuran 10.000 time step memiliki kedalaman 10.000 lapisan yang sangat sulit untuk dioptimasi.

- Mari kita ambil sebuah contoh. Misalkan kita sedang bekerja dengan masalah language modeling dan ada dua sekuens yang coba dipelajari model:

  - "The **cat**, which already ate ..., **was** full"
  - "The **cats**, which already ate ..., **were** full"
  - Titik-titik mewakili banyak kata di antaranya.

- Yang perlu kita pelajari di sini adalah bahwa "was" berpasangan dengan "cat" dan "were" berpasangan dengan "cats". RNN naif tidak terlalu baik dalam menangkap ketergantungan jangka panjang (long-term dependencies) seperti ini.

- Seperti yang telah kita bahas pada Deep neural networks, jaringan yang lebih dalam mengalami masalah vanishing gradient. Hal itu juga terjadi pada RNN dengan ukuran sekuens yang panjang.   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//16.png)   
  - Untuk menghitung kata "was", kita perlu menghitung gradien untuk semua hal di belakangnya. Mengalikan bilangan pecahan cenderung membuat gradien menghilang (vanish), sedangkan perkalian bilangan besar cenderung membuatnya meledak (explode).
  - Oleh karena itu beberapa bobot Anda mungkin tidak diperbarui dengan tepat.

- Pada masalah yang kita jelaskan, ini berarti sulit bagi jaringan untuk mengingat kata "was" jauh kembali ke kata "cat". Jadi dalam kasus ini, jaringan tidak akan mengidentifikasi kata tunggal/jamak sehingga tidak memberikan bentuk tata bahasa kata kerja was/were yang tepat.

- Kesimpulannya adalah RNN tidak bagus dalam menangani **long-term dependencies**.

- > Secara teori, RNN sepenuhnya mampu menangani "long-term dependencies" semacam itu. Manusia dapat memilih parameter dengan cermat agar RNN bisa menyelesaikan masalah mainan (toy problems) dalam bentuk ini. Sayangnya, dalam praktiknya, RNN tampaknya tidak mampu mempelajarinya. http://colah.github.io/posts/2015-08-Understanding-LSTMs/

- Masalah _vanishing gradients_ cenderung menjadi masalah yang lebih besar pada RNN dibandingkan masalah _exploding gradients_. Kita akan membahas cara menyelesaikannya di bagian berikutnya.

- Exploding gradients dapat dengan mudah terlihat ketika nilai bobot Anda menjadi `NaN`. Jadi salah satu cara mengatasi exploding gradient adalah dengan menerapkan **gradient clipping**, artinya jika gradien Anda lebih besar dari suatu ambang batas (threshold) tertentu, skalakan ulang sebagian vektor gradien Anda agar tidak terlalu besar. Jadi gradien dipotong (clipped) sesuai nilai maksimum tertentu.

  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//26.png)

- **Tambahan**:
  - Solusi untuk masalah Exploding gradient:
    - Truncated backpropagation.
      - Tidak memperbarui semua bobot sepanjang jalan mundur.
      - Tidak optimal. Anda tidak akan memperbarui semua bobot.
    - Gradient clipping.
  - Solusi untuk masalah Vanishing gradient:
    - Inisialisasi bobot (weight initialization).
      - Seperti inisialisasi He.
    - Echo state networks.
    - Menggunakan jaringan LSTM/GRU.
      - Paling populer.
      - Akan kita bahas berikutnya.

### Gated Recurrent Unit (GRU)
- GRU adalah jenis RNN yang dapat membantu mengatasi masalah vanishing gradient dan dapat mengingat long-term dependencies.

- Unit RNN dasar dapat divisualisasikan seperti ini:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//17.png)

- Kita akan merepresentasikan GRU dengan gambar yang serupa.

- Setiap lapisan pada **GRU** memiliki variabel baru `C` yang merupakan memory cell. Variabel ini dapat menentukan apakah sesuatu perlu diingat atau tidak.

- Pada GRU, C<sup>\<t></sup> = a<sup>\<t></sup>

- Persamaan pada GRU:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//18.png)
  - Update gate bernilai antara 0 dan 1.
    - Untuk memahami GRU, bayangkan bahwa update gate bernilai 0 atau 1 hampir sepanjang waktu.
  - Jadi kita memperbarui memory cell berdasarkan update gate dan sel sebelumnya.

- Mari kita ambil contoh kalimat kucing tadi dan terapkan untuk memahami persamaan ini:

  - Kalimat: "The **cat**, which already ate ........................, **was** full"

  - Kita anggap U bernilai 0 atau 1 dan merupakan bit yang memberi tahu apakah kata tunggal perlu diingat.

  - Memisahkan kata-kata dan melihat nilai C serta U di setiap posisi:

    - | Kata    | Update gate(U)                 | Cell memory (C) |
      | ------- | ------------------------------ | --------------- |
      | The     | 0                              | val             |
      | cat     | 1                              | new_val         |
      | which   | 0                              | new_val         |
      | already | 0                              | new_val         |
      | ...     | 0                              | new_val         |
      | was     | 1 (Saya tidak butuh ini lagi)  | newer_val       |
      | full    | ..                             | ..              |
- Gambar untuk GRU   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//19.png)
  
  - Gambar seperti di http://colah.github.io/posts/2015-08-Understanding-LSTMs/ sangat populer dan mempermudah pemahaman GRU dan LSTM. Namun Andrew Ng merasa lebih baik melihat persamaannya secara langsung.
- Karena update gate U biasanya berupa angka kecil seperti 0,00001, GRU tidak mengalami masalah vanishing gradient.
  
  - Dalam persamaan, hal ini membuat C<sup>\<t></sup> = C<sup>\<t-1></sup> dalam banyak kasus.
- Bentuk (Shapes):
  - Bentuk a<sup>\<t></sup> adalah (NoOfHiddenNeurons, 1)
  - c<sup>\<t></sup> sama dengan a<sup>\<t></sup>
  - c<sup>~\<t></sup> sama dengan a<sup>\<t></sup>
  - u<sup>\<t></sup> juga memiliki dimensi yang sama dengan a<sup>\<t></sup>
- Perkalian dalam persamaan tersebut adalah perkalian element-wise.
- Apa yang telah dijelaskan sejauh ini adalah unit GRU yang Disederhanakan (Simplified GRU). Sekarang mari kita jelaskan versi lengkapnya:
  - Full GRU berisi gate baru yang digunakan untuk menghitung kandidat C. Gate ini memberi tahu seberapa relevan C<sup>\<t-1></sup> terhadap C<sup>\<t></sup>.
  - Persamaan:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//20.png)
  - Bentuknya (shapes) sama.
- Jadi mengapa kita menggunakan arsitektur ini, mengapa tidak mengubahnya, bagaimana kita tahu arsitektur ini akan berhasil, mengapa tidak menambah gate lain, mengapa tidak menggunakan GRU yang lebih sederhana alih-alih full GRU; nah, para peneliti telah bereksperimen selama bertahun-tahun dengan berbagai macam arsitektur ini dalam banyak sekali versi yang berbeda serta mengatasi masalah vanishing gradient. Mereka menemukan bahwa full GRU adalah salah satu arsitektur RNN terbaik yang dapat digunakan untuk berbagai masalah. Anda dapat membuat desain Anda sendiri, tetapi perlu diingat bahwa GRU dan LSTM adalah standar industri.

### Long Short Term Memory (LSTM)
- LSTM - jenis RNN lain yang memungkinkan Anda memperhitungkan long-term dependencies. Model ini lebih kuat dan lebih umum daripada GRU.
- Pada LSTM, C<sup>\<t></sup> != a<sup>\<t></sup>
- Berikut adalah persamaan dari sebuah unit LSTM:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//21.png)
- Pada GRU kita memiliki update gate `U`, relevance gate `r`, dan variabel kandidat sel C<sup>\~\<t></sup>, sedangkan pada LSTM kita memiliki update gate `U` (terkadang disebut input gate `I`), forget gate `F`, output gate `O`, dan variabel kandidat sel C<sup>\~\<t></sup>.
- Gambar (terinspirasi oleh http://colah.github.io/posts/2015-08-Understanding-LSTMs/):    
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//22.png)
- Beberapa varian pada LSTM mencakup:
  - LSTM dengan **peephole connections**.
    - LSTM normal dengan C<sup>\<t-1></sup> disertakan pada setiap gate.
- Tidak ada yang lebih unggul secara universal antara LSTM dan variannya. Salah satu keunggulan GRU adalah kesederhanaannya sehingga dapat digunakan untuk membangun jaringan yang jauh lebih besar, tetapi LSTM lebih kuat dan lebih umum.

### Bidirectional RNN
- Masih ada beberapa gagasan untuk membantu Anda membangun sequence model yang jauh lebih kuat. Salah satunya adalah bidirectional RNN dan yang lainnya adalah Deep RNN.
- Seperti yang kita lihat sebelumnya, berikut adalah contoh tugas Named entity recognition:  
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//23.png)
- Nama **Teddy** tidak dapat dipelajari dari **He** dan **said**, tetapi dapat dipelajari dari **bears**.
- BiRNN mengatasi masalah ini.
- Berikut adalah arsitektur BRNN:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//24.png)
- Perhatikan bahwa BiRNN adalah **acyclic graph** (graf asiklik).
- Sebagian forward propagation berjalan dari kiri ke kanan, dan sebagian lainnya dari kanan ke kiri. Jaringan belajar dari kedua arah.
- Untuk membuat prediksi kita menggunakan y&#770;<sup>\<t></sup> dengan memanfaatkan kedua aktivasi yang berasal dari kiri dan kanan.
- Blok-blok di sini dapat berupa blok RNN apa saja termasuk RNN dasar, LSTM, atau GRU.
- Untuk banyak masalah NLP atau pemrosesan teks, BiRNN dengan LSTM tampaknya umum digunakan.
- Kekurangan BiRNN adalah Anda memerlukan keseluruhan sekuens terlebih dahulu sebelum dapat memprosesnya. Misalnya, dalam pengenalan ucapan langsung (live speech recognition), jika Anda menggunakan BiRNN maka Anda perlu menunggu orang yang berbicara berhenti agar dapat mengambil seluruh sekuens dan baru kemudian membuat prediksi.

### Deep RNN
- Dalam banyak kasus, RNN satu lapisan standar sudah dapat menyelesaikan masalah Anda. Namun pada beberapa masalah, menumpuk beberapa lapisan RNN berguna untuk membuat jaringan yang lebih dalam.
- Misalnya, deep RNN dengan 3 lapisan akan terlihat seperti ini:  
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//25.png)
- Pada jaringan feed-forward dalam (deep nets), bisa terdapat 100 atau bahkan 200 lapisan. Pada deep RNN, menumpuk 3 lapisan sudah dianggap dalam dan mahal untuk dilatih.
- Pada beberapa kasus Anda mungkin melihat beberapa lapisan jaringan feed-forward terhubung setelah sel rekuren (recurrent cell).


### Backpropagation pada RNN
- > Pada framework deep learning modern, Anda hanya perlu mengimplementasikan forward pass, dan framework akan menangani backward pass, sehingga sebagian besar insinyur deep learning tidak perlu repot dengan detail backward pass. Namun, jika Anda ahli dalam kalkulus dan ingin melihat detail backprop pada RNN, Anda dapat mengerjakan bagian opsional dari notebook ini.

- Kutipan tersebut diambil dari [notebook](https://www.coursera.org/learn/nlp-sequence-models/notebook/X20PE/building-a-recurrent-neural-network-step-by-step) ini. Jika Anda ingin melihat detail backpropagation beserta catatan pemrogramannya, silakan lihat notebook tertaut tersebut.

## Natural Language Processing & Word Embeddings

> Pemrosesan bahasa alami (NLP) dengan deep learning adalah kombinasi yang penting. Dengan menggunakan representasi vektor kata dan lapisan embedding, Anda dapat melatih recurrent neural networks dengan performa luar biasa di berbagai industri. Contoh aplikasinya adalah analisis sentimen, named entity recognition, dan penerjemahan mesin.

### Pengenalan Word Embeddings

#### Representasi Kata
- NLP telah direvolusi oleh deep learning dan khususnya oleh RNN serta deep RNN.
- Word embeddings adalah cara merepresentasikan kata. Ini memungkinkan algoritma Anda secara otomatis memahami analogi antar kata seperti "king" (raja) dan "queen" (ratu).
- Sejauh ini kita telah mendefinisikan bahasa kita melalui vocabulary. Lalu merepresentasikan kata-kata kita dengan vektor one-hot yang mewakili kata tersebut di dalam vocabulary.
  - Contoh gambarnya adalah:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//27.png)
  - Kita akan menggunakan notasi **O** <sub>idx</sub> untuk setiap kata yang direpresentasikan dengan one-hot seperti pada gambar.
  - Salah satu kelemahan representasi ini adalah memperlakukan kata sebagai entitas yang terisolasi sendiri dan tidak memungkinkan algoritma untuk melakukan generalisasi antar kata.
    - Contoh: "I want a glass of **orange** ______", model seharusnya memprediksi kata berikutnya sebagai **juice**.
    - Contoh serupa: "I want a glass of **apple** ______", model tidak akan mudah memprediksi **juice** di sini jika tidak pernah dilatih pada contoh tersebut. Kalaupun pernah, kedua contoh itu tidak saling berkaitan meskipun orange (jeruk) dan apple (apel) memiliki kemiripan.
  - Inner product antara dua vektor one-hot encoding mana pun adalah nol. Selain itu, jarak antar keduanya selalu sama.
- Jadi, alih-alih representasi one-hot, bukankah akan lebih baik jika kita dapat mempelajari representasi berbasis fitur (featurized representation) untuk masing-masing kata berikut: man, woman, king, queen, apple, dan orange?   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//28.png)
  - Setiap kata akan memiliki, misalnya, 300 fitur bertipe angka floating point.
  - Setiap kolom kata akan menjadi vektor berdimensi 300 yang akan menjadi representasinya.
  - Kita akan menggunakan notasi **e**<sub>5391</sub> untuk mendeskripsikan vektor fitur kata **man**.
  - Sekarang, jika kita kembali ke contoh yang telah kita bahas tadi:
    -  "I want a glass of **orange** ______" 
    -  "I want a glass of **apple** ______"
  - Orange dan apple kini berbagi banyak fitur serupa yang memudahkan algoritma untuk melakukan generalisasi di antara keduanya.
  - Kita menyebut representasi ini **Word embeddings**.
- Untuk memvisualisasikan word embeddings, kita menggunakan algoritma t-SNE untuk mereduksi fitur menjadi 2 dimensi agar mudah divisualisasikan:    
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//29.png)
  - Anda akan mendapatkan gambaran bahwa kata-kata yang lebih saling berkaitan berada lebih dekat satu sama lain.
- Istilah **word embeddings** berasal dari kebutuhan kita untuk menyematkan (embed) sebuah vektor unik ke dalam ruang berdimensi n.

#### Menggunakan Word Embeddings
- Mari kita lihat bagaimana kita dapat mengambil representasi fitur yang telah diekstrak dari setiap kata dan menerapkannya pada masalah Named entity recognition.
- Diberikan contoh berikut (dari named entity recognition):   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//30.png)
- **Sally Johnson** adalah nama seseorang.
- Setelah berlatih pada kalimat ini, model seharusnya menemukan bahwa kalimat "**Robert Lin** is an *apple* farmer" mengandung Robert Lin sebagai nama, karena apple dan orange memiliki representasi yang berdekatan.
- Sekarang jika Anda menguji model Anda dengan kalimat "**Mahmoud Badry** is a *durian* cultivator", jaringan tetap dapat mengenali nama tersebut meskipun belum pernah melihat kata *durian* sebelumnya (selama pelatihan). Itulah kekuatan dari representasi kata.
- Algoritma yang digunakan untuk mempelajari **word embeddings** dapat memeriksa miliaran kata dari teks tak berlabel - misalnya, 100 miliar kata - dan mempelajari representasinya dari teks tersebut.
- Transfer learning dan word embeddings:
  1. Pelajari word embeddings dari korpus teks besar (1-100 miliar kata).
     - Atau unduh pre-trained embedding secara online.
  2. Transfer embedding ke tugas baru dengan training set yang lebih kecil (katakanlah, 100 ribu kata).
  3. Opsional: lanjutkan melakukan finetune pada word embeddings dengan data baru.


     - Anda perlu melakukan hal ini jika training set Anda yang lebih kecil (dari langkah 2) cukup besar.
- Word embeddings cenderung membuat perbedaan terbesar ketika tugas yang Anda kerjakan memiliki training set yang relatif lebih kecil.
- Selain itu, salah satu keuntungan menggunakan word embeddings adalah mengurangi ukuran input!
  - 10.000 one-hot dibandingkan dengan vektor 300 fitur.
- Word embeddings memiliki hubungan yang menarik dengan tugas pengenalan wajah (face recognition):   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//31.png)
  - Pada masalah ini, kita mengodekan (encode) setiap wajah ke dalam sebuah vektor lalu memeriksa seberapa mirip vektor-vektor tersebut.
  - Istilah **encoding** dan **embeddings** memiliki makna yang serupa di sini.
- Pada tugas word embeddings, kita mempelajari representasi untuk setiap kata dalam vocabulary kita (tidak seperti encoding gambar di mana kita harus memetakan setiap gambar baru ke suatu vektor berdimensi n). Kita akan membahas algoritmanya di bagian berikutnya.

#### Sifat-sifat Word Embeddings
- Salah satu sifat word embeddings yang paling menarik adalah kemampuannya membantu penalaran analogi (analogy reasoning). Meskipun penalaran analogi mungkin bukan aplikasi NLP yang paling penting secara langsung, hal ini dapat memberikan gambaran tentang apa yang bisa dilakukan word embeddings.
- Contoh analogi:
  - Diberikan tabel word embeddings berikut:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//32.png)
  - Dapatkah kita menyimpulkan hubungan berikut:
    - Man ==> Woman
    - King ==> ??
  - Mari kita kurangkan e<sub>Man</sub> dengan e<sub>Woman</sub>. Hasilnya akan sama dengan vektor `[-2  0  0  0]`
  - Serupa dengan itu, e<sub>King</sub> - e<sub>Queen</sub> = `[-2  0  0  0]`
  - Jadi perbedaannya adalah tentang gender pada keduanya.   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//33.png)
    - Vektor ini merepresentasikan gender.
    - Gambar ini adalah visualisasi 2D dari vektor 4D yang diekstrak oleh algoritma t-SNE. Ini hanyalah gambar untuk visualisasi. Jangan mengandalkan algoritma t-SNE untuk mencari kesejajaran/analogi.
  - Jadi kita dapat merumuskan ulang masalah untuk mencari:
    - e<sub>Man</sub> - e<sub>Woman</sub> ≈ e<sub>King</sub> - e<sub>??</sub>
  - Ini juga dapat direpresentasikan secara matematis dengan:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//34.png)
  - Ternyata e<sub>Queen</sub> adalah solusi terbaik di sini yang menghasilkan vektor paling mirip.
- Cosine similarity - fungsi kemiripan yang paling umum digunakan:
  - Persamaan:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//35.png)
    - $$\text{CosineSimilarity(u, v)} = \frac {u . v} {||u||_2 ||v||_2} = cos(\theta)$$
    - Bagian atas merepresentasikan inner product dari vektor `u` dan `v`. Nilainya akan besar jika kedua vektor sangat mirip.
- Anda juga dapat menggunakan jarak Euclidean sebagai fungsi kemiripan (tetapi metrik ini lebih mengukur ketidakmiripan, sehingga Anda harus mengambilnya dengan tanda negatif).
- Kita dapat menggunakan persamaan ini untuk menghitung kemiripan antar word embeddings serta pada masalah analogi di mana `u` = e<sub>w</sub> dan `v` = e<sub>king</sub> - e<sub>man</sub> + e<sub>woman</sub>.

#### Matriks Embedding
- Saat mengimplementasikan algoritma untuk mempelajari word embedding, apa yang akhirnya Anda pelajari adalah sebuah **<u>matriks embedding</u>**.
- Mari kita ambil contoh:
  - Misalkan kita menggunakan 10.000 kata sebagai vocabulary kita (ditambah token `<UNK>`).
  - Algoritma harus membuat matriks `E` dengan bentuk (shape) (300, 10000) apabila kita mengekstrak 300 fitur.   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//36.png)
  - Jika O<sub>6257</sub> adalah one-hot encoding dari kata **orange** dengan bentuk (10000, 1), maka   
    _np.dot(`E`,O<sub>6257</sub>) = e<sub>6257</sub>_ yang bentuknya adalah (300, 1).
  - Secara umum _np.dot(`E`, O<sub>j</sub>) = e<sub>j</sub>_
- Di bagian berikutnya, Anda akan melihat bahwa pertama-tama kita menginisialisasi `E` secara acak lalu mencoba mempelajari seluruh parameter dari matriks ini.
- Dalam praktiknya, tidak efisien menggunakan perkalian dot ketika Anda mencoba mengekstrak embedding dari kata tertentu; sebagai gantinya, kita akan menggunakan slicing untuk mengambil kolom tertentu. Di Keras terdapat lapisan embedding (embedding layer) yang mengekstrak kolom ini tanpa perkalian matriks.

### Mempelajari Word Embeddings: Word2Vec & GloVe

#### Mempelajari Word Embeddings
- Mari kita mulai mempelajari beberapa algoritma yang dapat mempelajari word embeddings.
- Pada awalnya, algoritma word embeddings cukup kompleks, tetapi kemudian menjadi semakin sederhana.
- Kita akan mulai dengan mempelajari contoh yang kompleks untuk membangun intuisi yang lebih baik.
- **<u>Neural language model</u>**:
  - Mari kita mulai dengan sebuah contoh:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//37.png)
  - Kita ingin membangun language model sehingga kita dapat memprediksi kata berikutnya.
  - Jadi kita menggunakan neural network ini untuk mempelajari language model:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//38.png)
    - Kita mendapatkan e<sub>j</sub> melalui `np.dot(`E`,o<sub>j</sub>)`
    - Lapisan NN memiliki parameter `W1` dan `b1` sedangkan lapisan softmax memiliki parameter `W2` dan `b2`.
    - Dimensi input adalah (300*6, 1) jika ukuran jendela (window size) adalah 6 (enam kata sebelumnya).
    - Di sini kita mengoptimasi matriks `E` dan parameter-parameter lapisan. Kita perlu memaksimalkan likelihood untuk memprediksi kata berikutnya berdasarkan konteks (kata-kata sebelumnya).
  - Model ini dibangun pada tahun 2003 dan cenderung bekerja cukup baik untuk mempelajari word embeddings.
- Pada contoh terakhir kita mengambil jendela 6 kata yang berada di belakang kata yang ingin diprediksi. Ada pilihan lain saat kita mencoba mempelajari word embeddings.
  - Misalkan kita punya contoh: "I want a glass of orange **juice** to go along with my cereal"
  - Untuk mempelajari **juice**, pilihan **konteks** meliputi:
    1. 4 kata terakhir.
       - Kita menggunakan jendela 4 kata terakhir (4 adalah hyperparameter), "<u>a glass of orange</u>" dan mencoba memprediksi kata berikutnya darinya.
    2. 4 kata di kiri dan di kanan.
       - "<u>a glass of orange</u>" dan "<u>to go along with</u>"
    3. 1 kata terakhir.
       - "<u>orange</u>"
    4. 1 kata di sekitar (nearby).
       - Kata "<u>glass</u>" berada dekat dengan juice.
       - Ini adalah gagasan dari model **skip-grams**. 
       - Gagasannya jauh lebih sederhana dan bekerja sangat baik.
       - Kita akan membahas ini di bagian berikutnya.
- Para peneliti menemukan bahwa jika Anda benar-benar ingin membangun _language model_, wajar untuk menggunakan beberapa kata terakhir sebagai konteks. Namun jika tujuan utama Anda sebenarnya adalah mempelajari _word embedding_, maka Anda dapat menggunakan semua konteks lain tersebut dan semuanya akan menghasilkan word embeddings yang sangat bermakna juga.
- Singkatnya, masalah language modeling merumuskan masalah machine learning di mana Anda memasukkan konteks (seperti empat kata terakhir) dan memprediksi beberapa kata target. Dan merumuskan masalah tersebut memungkinkan Anda mempelajari word embeddings yang bagus.

#### Word2Vec
- Sebelum memperkenalkan Word2Vec, mari kita bahas **skip-grams**:
  - Sebagai contoh, kita memiliki kalimat: "I want a glass of orange juice to go along with my cereal"
  - Kita akan memilih **konteks (context)** dan **target**.
  - Target dipilih secara acak berdasarkan jendela (window) dengan ukuran tertentu.
  
    | Context | Target | Seberapa jauh |
    | ------- | ------ | ------------- |
    | orange  | juice  | +1            |
    | orange  | glass  | -2            |
    | orange  | my     | +6            |

    Kita telah mengubah masalah ini menjadi masalah supervised learning.
  - Ini bukan masalah pembelajaran yang mudah karena belajar dalam rentang -10/+10 kata (10 adalah contoh) cukup sulit.
  - Kita ingin mempelajari ini untuk mendapatkan model word embeddings kita.
- Model Word2Vec:
  - Ukuran vocabulary = 10.000 kata
  - Katakanlah kata konteks adalah `c` dan kata target adalah `t`
  - Kita ingin mempelajari pemetaan `c` ke `t`
  - Kita mendapatkan e<sub>c</sub> melalui `E`. o<sub>c</sub>
  - Lalu kita menggunakan lapisan softmax untuk mendapatkan `P(t|c)` yaitu y&#770;
  - Kita juga akan menggunakan fungsi cross-entropy loss.
  - Model ini disebut model skip-grams.
- Model terakhir ini memiliki masalah pada lapisan softmax:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//39.png)
  - Di sini kita menjumlahkan 10.000 angka yang sesuai dengan jumlah kata dalam vocabulary kita.
  - Jika angka ini lebih besar, katakanlah 1 juta, komputasinya akan menjadi sangat lambat.
- Salah satu solusi untuk masalah tersebut adalah menggunakan "**Hierarchical softmax classifier**" yang bekerja seperti pengklasifikasi pohon (tree classifier).   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//40.png)
- Dalam praktiknya, hierarchical softmax classifier tidak menggunakan pohon seimbang seperti yang digambarkan. Kata-kata yang umum berada di bagian atas dan yang kurang umum berada di bagian bawah.
- Bagaimana cara melakukan sampling konteks **c**?
  - Salah satu caranya adalah memilih konteks secara acak dari korpus Anda.
  - Jika dilakukan seperti itu, akan ada kata-kata yang sering muncul seperti "the, of, a, and, to, .." yang dapat mendominasi kata-kata lain seperti "orange, apple, durian,...".
  - Dalam praktiknya, kita tidak mengambil konteks secara acak merata (uniformly random), melainkan ada beberapa heuristik untuk menyeimbangkan kata-kata umum dan kata-kata tidak umum.
- Makalah word2vec mencakup 2 gagasan untuk mempelajari word embeddings. Salah satunya adalah model skip-gram dan yang lainnya adalah CBoW (continuous bag-of-words).

#### Negative Sampling
- Negative sampling memungkinkan Anda melakukan sesuatu yang mirip dengan model skip-gram, tetapi dengan algoritma pembelajaran yang jauh lebih efisien. Kita akan membuat masalah pembelajaran yang berbeda.
- Diberikan contoh berikut:
  
  - "I want a glass of orange juice to go along with my cereal"
- Sampling-nya akan terlihat seperti ini:
- | Context | Word  | Target |
  | ------- | ----- | ------ |
  | orange  | juice | 1      |
  | orange  | king  | 0      |
  | orange  | book  | 0      |
  | orange  | the   | 0      |
  | orange  | of    | 0      |

  Kita mendapatkan contoh positif dengan menggunakan teknik skip-grams yang sama, dengan jendela tetap di sekitarnya.
- Untuk menghasilkan contoh negatif, kita memilih sebuah kata secara acak dari vocabulary.
- Perhatikan bahwa kita mendapatkan kata "of" sebagai contoh negatif meskipun kata itu muncul dalam kalimat yang sama.
- Jadi langkah-langkah untuk menghasilkan sampel adalah:
  1. Pilih satu konteks positif.
  2. Pilih k konteks negatif dari kamus.
- k direkomendasikan bernilai antara 5 hingga 20 pada dataset kecil. Untuk dataset yang lebih besar - 2 hingga 5.
- Kita akan memiliki rasio k contoh negatif terhadap 1 contoh positif dalam data yang kita kumpulkan.
- Sekarang mari kita definisikan model yang akan mempelajari masalah supervised learning ini:
  - Katakanlah kata konteksnya adalah `c`, katanya adalah `t`, dan `y` adalah targetnya.
  - Kita akan menerapkan model regresi logistik (logistic regression) sederhana.   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//41.png)
  - Model regresi logistik tersebut dapat digambarkan seperti ini:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//42.png)
  - Jadi kita seolah-olah memiliki 10.000 masalah klasifikasi biner, dan kita hanya melatih k+1 pengklasifikasi di antaranya pada setiap iterasi.
- Cara memilih sampel negatif:
  - Kita dapat melakukan sampling berdasarkan frekuensi empiris dalam korpus kata, yang berarti berdasarkan seberapa sering kata yang berbeda muncul. Namun masalahnya adalah kita akan mendapatkan lebih banyak kata yang sering muncul seperti _the, of, and..._
  - Cara terbaik adalah melakukan sampling dengan persamaan ini (menurut para penulisnya):   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//43.png)

#### Vektor Kata GloVe
- GloVe adalah algoritma lain untuk mempelajari word embedding. Algoritma ini adalah yang paling sederhana di antara semuanya.
- Ini tidak sesering digunakan seperti model word2vec atau skip-gram, tetapi memiliki banyak penggemar karena kesederhanaannya.
- GloVe adalah singkatan dari Global vectors for word representation.
- Mari kita gunakan contoh sebelumnya: "I want a glass of orange juice to go along with my cereal".
- Kita akan memilih konteks dan target dari pilihan yang telah disebutkan di bagian sebelumnya.
- Kemudian kita akan menghitung nilai ini untuk setiap pasangan: X<sub>ct</sub> = jumlah kemunculan `t` dalam konteks `c`.
- X<sub>ct</sub> = X<sub>tc</sub> jika kita memilih pasangan jendela (window pair), tetapi keduanya tidak akan sama jika kita memilih kata-kata sebelumnya saja misalnya. Pada GloVe mereka menggunakan jendela yang berarti nilainya sama.
- Modelnya didefinisikan seperti ini:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//44.png)
- f(x) - suku pembobot (weighting term), digunakan untuk banyak alasan yang meliputi:
  - Masalah `log(0)`, yang mungkin terjadi jika tidak ada pasangan untuk nilai target dan konteks tertentu.
  - Tidak memberikan bobot yang terlalu besar untuk stop words seperti "is", "the", dan "this" yang muncul berkali-kali.
  - Tidak memberikan bobot yang terlalu kecil untuk kata-kata yang jarang muncul.
- **Theta** dan **e** bersifat simetris yang membantu mendapatkan word embedding akhir. 

- _Kesimpulan tentang word embeddings:_
  - Jika ini adalah percobaan pertama Anda, sebaiknya coba unduh pre-trained model yang sudah dibuat dan biasanya bekerja paling baik.
  - Jika Anda memiliki cukup data, Anda dapat mencoba mengimplementasikan salah satu algoritma yang tersedia.
  - Karena word embeddings sangat mahal secara komputasi untuk dilatih, sebagian besar praktisi ML akan memuat himpunan embedding yang sudah dilatih sebelumnya (pre-trained).
  - Catatan terakhir adalah Anda tidak dapat menjamin bahwa sumbu (axis) yang digunakan untuk merepresentasikan fitur akan sejajar dengan baik terhadap sumbu yang mudah diinterpretasikan manusia seperti gender, kebangsawanan (royal), atau usia.

### Aplikasi Menggunakan Word Embeddings

#### Klasifikasi Sentimen
- Seperti yang telah kita bahas sebelumnya, klasifikasi sentimen adalah proses menentukan apakah sebuah teks memiliki ulasan positif atau negatif. Ini sangat berguna dalam NLP dan digunakan dalam banyak sekali aplikasi. Contohnya adalah sebagai berikut:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//45.png)
- Salah satu tantangannya adalah Anda mungkin tidak memiliki data pelatihan berlabel yang sangat besar untuk itu, tetapi menggunakan word embeddings dapat membantu mengatasi hal ini.
- Ukuran dataset yang umum bervariasi dari 10.000 hingga 100.000 kata.
- Model klasifikasi sentimen sederhana akan terlihat seperti ini:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//46.png)
  - Matriks embedding mungkin telah dilatih pada katakanlah 100 miliar kata.
  - Jumlah fitur pada word embedding adalah 300.
  - Kita dapat menggunakan **penjumlahan (sum)** atau **rata-rata (average)** dari seluruh kata lalu meneruskannya ke pengklasifikasi softmax. Itu membuat pengklasifikasi ini bekerja untuk kalimat pendek maupun panjang.
- Salah satu masalah dari model sederhana ini adalah ia mengabaikan urutan kata. Misalnya "Completely lacking in **good** taste, **good** service, and **good** ambience" memiliki kata _good_ sebanyak 3 kali tetapi itu adalah ulasan negatif.
- Model yang lebih baik menggunakan RNN untuk menyelesaikan masalah ini:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//47.png)
  - Jadi jika Anda melatih algoritma ini, Anda akan mendapatkan algoritma klasifikasi sentimen yang cukup bagus.
  - Selain itu, model ini akan melakukan generalisasi lebih baik bahkan jika kata-katanya tidak ada dalam dataset Anda. Misalnya Anda memiliki kalimat "Completely **<u>absent</u>** of good taste, good service, and good ambience", maka meskipun kata "absent" tidak ada dalam training set berlabel Anda, jika kata tersebut ada di dalam korpus 1 miliar atau 100 miliar kata yang digunakan untuk melatih word embeddings, model mungkin tetap bisa menebaknya dengan benar dan melakukan generalisasi jauh lebih baik bahkan terhadap kata-kata yang ada di training set pelatihan word embeddings tetapi belum tentu ada di training set berlabel khusus untuk masalah klasifikasi sentimen Anda.


#### Debiasing Word Embeddings
- Kita ingin memastikan bahwa word embeddings kita bebas dari bentuk bias yang tidak diinginkan, seperti bias gender, bias etnis, dan sebagainya.
- Hasil yang mengerikan pada word embeddings yang telah dilatih dalam konteks Analogi:
  - Man : Computer_programmer sebagaimana Woman : **Homemaker**
  - Father : Doctor sebagaimana Mother : **Nurse**
- Word embeddings dapat mencerminkan bias gender, etnis, usia, orientasi seksual, dan bias lain dari teks yang digunakan untuk melatih model.
- Algoritma pembelajaran secara umum membuat keputusan penting dan tidak boleh bias.
- Andrew berpendapat kita sebenarnya memiliki gagasan yang lebih baik untuk mengurangi bias dalam AI dengan cepat dibandingkan mengurangi bias pada umat manusia dengan cepat, meskipun masih banyak pekerjaan yang harus dilakukan.
- Langkah-langkah mengatasi bias pada word embeddings:
  - Gagasan dari makalah: https://arxiv.org/abs/1607.06520
  - Diberikan embedding yang telah dipelajari berikut:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//48.png)
  - Kita perlu menyelesaikan masalah **bias gender** di sini. Langkah-langkah yang akan kita bahas dapat membantu mengatasi masalah bias apa pun, tetapi di sini kita berfokus pada bias gender.
  - Berikut adalah langkah-langkahnya:
    1. Identifikasi arah (direction):
       - Hitung selisih antara:
         - e<sub>he</sub> - e<sub>she</sub>
         - e<sub>male</sub> - e<sub>female</sub>
         - ....
       - Pilih beberapa k selisih dan rata-ratakan.
       - Ini akan membantu Anda menemukan hal berikut:   
         ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//49.png)
       - Dengan itu kita telah menemukan arah bias yang berupa vektor 1D dan vektor non-bias yang berupa vektor 299D.
    2. Netralkan (Neutralize): Untuk setiap kata yang tidak bersifat definisional, proyeksikan untuk menghilangkan bias.
       - Babysitter dan doctor perlu bersifat netral sehingga kita memproyeksikannya pada sumbu non-bias terhadap arah bias:   
         ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//50.png)
         - Setelah itu keduanya akan setara dalam hal gender.
         - Untuk melakukan ini para penulis makalah melatih pengklasifikasi untuk menentukan kata-kata mana yang perlu dinetralkan dan mana yang tidak.
    3. Samakan jarak pasangan (Equalize pairs):
       - Kita ingin setiap pasangan hanya memiliki perbedaan dalam hal gender. Seperti:
         - Grandfather - Grandmother
         - He - She
         - Boy - Girl
       - Kita ingin melakukan ini karena jarak antara grandfather dan babysitter lebih besar daripada antara babysitter dan grandmother:   
         ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//51.png)
       - Untuk melakukannya, kita memindahkan grandfather dan grandmother ke titik di mana keduanya berada tepat di tengah sumbu non-bias.
       - Ada sejumlah kata tertentu yang perlu Anda perlakukan seperti ini dalam langkah-langkah Anda. Jumlah kata tersebut relatif sedikit.


## Sequence Models & Mekanisme Attention

> Sequence models dapat diperkuat menggunakan mekanisme attention. Algoritma ini akan membantu model Anda memahami di mana ia harus memfokuskan perhatiannya berdasarkan suatu sekuens input. Minggu ini, Anda juga akan belajar tentang pengenalan ucapan (speech recognition) dan cara menangani data audio.

### Berbagai Arsitektur Sequence-to-Sequence

#### Model Dasar
- Pada bagian ini kita akan belajar tentang model sequence to sequence - _Many to Many_ - yang berguna dalam berbagai aplikasi termasuk penerjemahan mesin dan pengenalan ucapan.
- Mari kita mulai dengan model dasar:
  - Diberikan masalah penerjemahan mesin ini di mana X adalah sekuens bahasa Prancis dan Y adalah sekuens bahasa Inggris.   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//52.png)
  - Arsitektur kita akan mencakup **encoder** dan **decoder**.
  - Encoder adalah RNN - termasuk LSTM atau GRU - yang mengambil sekuens input lalu menghasilkan sebuah vektor yang seharusnya merepresentasikan keseluruhan input.
  - Setelah itu jaringan decoder, yang juga merupakan RNN, mengambil representasi yang dibangun oleh encoder dan menghasilkan sekuens baru.   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//53.png)
  - Gagasan ini berasal dari makalah-makalah berikut:
    - [Sutskever et al., 2014. Sequence to sequence learning with neural networks](https://arxiv.org/abs/1409.3215)
    - [Cho et al., 2014. Learning phrase representations using RNN encoder-decoder for statistical machine translation](https://arxiv.org/abs/1406.1078)
- Arsitektur yang mirip dengan yang disebutkan di atas juga bekerja untuk masalah image captioning (pemberian keterangan gambar):
  - Pada masalah ini X adalah gambar, sedangkan Y adalah kalimat (caption).
  - Gambar arsitektur modelnya:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//54.png)
  - Arsitektur ini menggunakan CNN yang sudah dilatih sebelumnya (seperti AlexNet) sebagai encoder untuk gambar, dan decoder-nya adalah RNN.
  - Gagasannya berasal dari makalah-makalah berikut (keduanya berbagi gagasan serupa):
    - [Maoet et. al., 2014. Deep captioning with multimodal recurrent neural networks](https://arxiv.org/abs/1412.6632)
    - [Vinyals et. al., 2014. Show and tell: Neural image caption generator](https://arxiv.org/abs/1411.4555)
    - [Karpathy and Li, 2015. Deep visual-semantic alignments for generating image descriptions](https://cs.stanford.edu/people/karpathy/cvpr2015.pdf)

#### Memilih Kalimat yang Paling Mungkin
- Terdapat beberapa kesamaan antara language model yang telah kita pelajari sebelumnya dengan model penerjemahan mesin yang baru saja kita bahas, tetapi ada juga beberapa perbedaan.
- Language model yang telah kita pelajari sangat mirip dengan bagian decoder dari model penerjemahan mesin, kecuali untuk a<sup>\<0></sup>   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//55.png)
- Formulasi masalahnya juga berbeda:
  - Pada language model: P(y<sup>\<1></sup>, ..., y<sup>\<Ty></sup>)
  - Pada penerjemahan mesin: P(y<sup>\<1></sup>, ..., y<sup>\<Ty></sup> | x<sup>\<1></sup>, ..., x<sup>\<Tx></sup>)
- Yang tidak kita inginkan dalam model penerjemahan mesin adalah melakukan sampling output secara acak. Hal ini dapat memberikan beberapa pilihan sebagai output, dan terkadang Anda bisa mendapatkan sampel output yang buruk.
  - Contoh: 
    - X = "Jane visite l’Afrique en septembre."
    - Y mungkin berupa:
      - Jane is visiting Africa in September.
      - Jane is going to be visiting Africa in September.
      - In September, Jane will visit Africa.
- Jadi kita perlu mendapatkan output terbaik yang mungkin dihasilkan:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//56.png)
- Algoritma yang paling umum adalah beam search, yang akan kita jelaskan di bagian berikutnya.
- Mengapa tidak menggunakan greedy search? Mengapa tidak mengambil pilihan terbaik setiap saat?
  - Ternyata pendekatan ini tidak benar-benar berhasil!
  - Mari kita jelaskan dengan sebuah contoh:
    - Output terbaik untuk contoh yang kita bicarakan adalah "Jane is visiting Africa in September."
    - Misalkan saat Anda memilih dengan pendekatan greedy, dua kata pertamanya adalah "Jane is", kata yang mungkin muncul setelahnya adalah "going" karena "going" adalah kata yang paling umum muncul setelah "<Noun> is" sehingga hasilnya mungkin terlihat seperti ini: "Jane is going to be visiting Africa in September.". Dan itu bukanlah solusi terbaik/optimal.
- Jadi yang lebih baik daripada pendekatan greedy adalah mendapatkan solusi pendekatan (approximate solution) yang akan berusaha memaksimalkan output (persamaan terakhir di atas).

#### Beam Search
- Beam search adalah algoritma yang paling luas digunakan untuk mendapatkan sekuens output terbaik. Ini adalah algoritma pencarian heuristik.
- Untuk mengilustrasikan algoritmanya, kita akan tetap menggunakan contoh dari bagian sebelumnya. Kita menginginkan Y = "Jane is visiting Africa in September."
- Algoritma ini memiliki parameter `B` yang merupakan beam width (lebar beam). Mari kita ambil `B = 3` yang berarti algoritma akan mengambil 3 output sekaligus.
- Pada langkah pertama Anda akan mendapatkan kata ["in", "jane", "september"] sebagai kandidat terbaik.
- Lalu untuk setiap kata pada output pertama, ambil B kata berikutnya (kedua) dan pilih B kombinasi terbaik teratas di mana yang terbaik adalah yang memberikan nilai tertinggi dari perkalian kedua probabilitas - P(y<sup>\<1></sup>|x) * P(y<sup>\<2></sup>|x,y<sup>\<1></sup>). Jadi kita kemudian akan memiliki ["in september", "jane is", "jane visit"]. Perhatikan bahwa kita secara otomatis membuang _september_ sebagai kata pertama.
- Ulangi proses yang sama dan dapatkan B kata terbaik untuk ["september", "is", "visit"] dan seterusnya.
- Dalam algoritma ini, pertahankan hanya B instans dari jaringan Anda.
- Jika `B = 1`, maka ini akan menjadi greedy search.

#### Penyempurnaan pada Beam Search
- Di bagian sebelumnya, kita telah membahas beam search dasar. Di bagian ini, kita akan mencoba melakukan beberapa penyempurnaan padanya.
- Hal pertama adalah **Optimasi panjang (Length optimization)**
  - Pada beam search kita berusaha mengoptimalkan:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//56.png)
  - Dan untuk melakukannya kita mengalikan:   
    P(y<sup>\<1></sup> | x) * P(y<sup>\<2></sup> | x, y<sup>\<1></sup>) * ... * P(y<sup>\<t></sup> | x, y<sup>\<y(t-1)></sup>)
  - Setiap probabilitas adalah bilangan pecahan, hampir selalu berupa pecahan kecil.
  - Mengalikan pecahan-pecahan kecil akan menyebabkan **numerical underflow (overflow numerik)**. Artinya nilainya terlalu kecil bagi representasi floating point di komputer Anda untuk disimpan secara akurat.
  - Jadi dalam praktiknya kita menggunakan **penjumlahan log dari probabilitas (summing logs of probabilities)** alih-alih mengalikan secara langsung.   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//57.png)
  - Namun ada masalah lain. Kedua fungsi optimasi yang telah kita sebutkan lebih menyukai sekuens pendek daripada yang panjang. Karena mengalikan lebih banyak pecahan menghasilkan nilai yang lebih kecil, sehingga lebih sedikit pecahan memberikan hasil lebih besar.
  - Jadi ada langkah tambahan - membagi dengan jumlah elemen dalam sekuens.   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//58.png)
    - alpha adalah hyperparameter yang perlu disetel (tune).
    - Jika alpha = 0 - tidak ada normalisasi panjang sekuens.
    - Jika alpha = 1 - normalisasi panjang sekuens penuh.
    - Dalam praktiknya alpha = 0,7 adalah nilai yang bagus (berada di antara dua ekstrem).
- Hal kedua adalah bagaimana kita dapat memilih `B` terbaik?
  - Semakin besar B - semakin besar kemungkinannya, semakin baik hasilnya. Namun akan semakin mahal secara komputasi.
  - Dalam praktiknya, pada lingkungan produksi Anda mungkin melihat `B=10`.
  - `B=100`, `B=1000` jarang digunakan (terkadang digunakan pada lingkungan riset).
  - Tidak seperti algoritma pencarian eksak seperti BFS (Breadth First Search) atau DFS (Depth First Search), Beam Search berjalan lebih cepat namun tidak dijamin menemukan solusi eksak.

#### Analisis Error pada Beam Search
- Kita telah membahas sebelumnya mengenai **Error analysis** pada kursus _"Structuring Machine Learning Projects"_. Kita akan menerapkan konsep-konsep tersebut untuk meningkatkan algoritma beam search kita.
- Kita akan menggunakan analisis error untuk mengetahui apakah hyperparameter `B` dari beam search yang menjadi masalah (tidak mendapatkan solusi optimal) ataukah pada bagian RNN kita.
- Mari kita ambil contoh:
  - Info awal:
    - x = "Jane visite l’Afrique en septembre."
    - y<sup>*</sup> = "Jane visits Africa in September." - jawaban yang benar
    - y&#770; = "Jane visited Africa last September." - jawaban yang dihasilkan oleh model
  - Model kita menghasilkan hasil yang kurang baik.
  - Sekarang kita ingin tahu siapa yang patut disalahkan - RNN atau beam search.
  - Untuk melakukannya, kita menghitung P(y<sup>*</sup> | X) dan P(y&#770; | X). Ada dua kasus:
    - Kasus 1 (P(y<sup>*</sup> | X)  > P(y&#770; | X)): 
      - Kesimpulan: Beam search yang bersalah.
    - Kasus 2 (P(y<sup>*</sup> | X)  <= P(y&#770; | X)): 
      - Kesimpulan: Model RNN yang bersalah.
- Proses analisis error adalah sebagai berikut:
  - Anda memilih N contoh error dan membuat tabel berikut:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//59.png)
  - `B` untuk beam search, `R` untuk RNN.
  - Hitung jumlahnya dan putuskan bagian mana yang akan dikerjakan selanjutnya.

#### BLEU Score
- Salah satu tantangan penerjemahan mesin adalah bahwa untuk sebuah kalimat dalam satu bahasa, terdapat satu atau lebih kemungkinan terjemahan yang baik dalam bahasa lain. Jadi bagaimana kita mengevaluasi hasilnya?
- Cara kita melakukannya adalah dengan menggunakan **BLEU score**. BLEU adalah singkatan dari _bilingual evaluation understudy_.
- Intuisinya adalah: selama terjemahan yang dihasilkan mesin cukup dekat dengan salah satu referensi yang diberikan oleh manusia, maka terjemahan tersebut akan mendapatkan BLEU score yang tinggi.
- Mari kita ambil contoh:
  - X = "Le chat est sur le tapis."
  - Y1 = "The cat is on the mat." (referensi manusia 1)
  - Y2 = "There is a cat on the mat." (referensi manusia 2)
  - Misalkan mesin menghasilkan output: "the the the the the the the."
  - Salah satu cara mengevaluasi output mesin adalah dengan melihat setiap kata dalam output dan memeriksa apakah kata tersebut ada di dalam referensi. Ini disebut _precision_:
    - precision = 7/7 karena "the" muncul di Y1 atau Y2
  - Ini bukanlah ukuran yang berguna!
  - Kita dapat menggunakan modified precision di mana kita mencari referensi dengan jumlah maksimum kemunculan suatu kata tertentu dan membatasi kemunculan maksimum kata tersebut pada angka itu. Jadi:
    - modified precision = 2/7 karena nilai maksimumnya adalah 2 pada Y1
    - Kita memotong (clip) 7 kemunculan tersebut dengan batas maksimum yaitu 2.
  - Di sini kita melihat satu kata pada satu waktu - unigrams, kita juga dapat melihat n-grams.
- BLEU score pada bigrams
  - **n-grams** biasanya dikumpulkan dari korpus teks atau ucapan. Ketika itemnya berupa kata-kata, **n-grams** dapat juga disebut shingles. Sebuah **n-gram** berukuran 1 disebut sebagai "unigram"; ukuran 2 adalah "bigram" (atau, lebih jarang, "digram"); ukuran 3 adalah "trigram".
  - X = "Le chat est sur le tapis."
  - Y1 = "The cat is on the mat."
  - Y2 = "There is a cat on the mat."
  - Misalkan mesin menghasilkan output: "the cat the cat on the mat."
  - Bigrams pada output mesin:
  
    | Pasangan   | Count | Count clip |
    | ---------- | ----- | ---------- |
    | the cat    | 2     | 1 (Y1)     |
    | cat the    | 1     | 0          |
    | cat on     | 1     | 1 (Y2)     |
    | on the     | 1     | 1 (Y1)     |
    | the mat    | 1     | 1 (Y1)     |
    | **Total**  | 6     | 4          |

    Modified precision = sum(Count clip) / sum(Count) = 4/6
- Berikut adalah persamaan untuk modified precision pada kasus n-grams:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//60.png)
- Mari kita satukan untuk memformalkan BLEU score:
  - **P<sub>n</sub>** = Skor Bleu pada satu jenis n-gram
  - **Combined BLEU score** = BP * exp(1/n * sum(P<sub>n</sub>))
    - Misalnya jika kita menginginkan BLEU untuk 4, kita menghitung P<sub>1</sub>, P<sub>2</sub>, P<sub>3</sub>, P<sub>4</sub> lalu merata-ratakannya dan mengambil nilai exp-nya.
  - **BP** disebut **BP penalty** yang merupakan singkatan dari brevity penalty (penalti keringkasan). Ternyata jika mesin menghasilkan sedikit kata, ia akan mendapat skor lebih baik sehingga kita perlu menangani hal tersebut.   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//62.png)
- BLEU score memiliki beberapa implementasi open source. 
- Metrik ini digunakan di berbagai sistem seperti penerjemahan mesin dan image captioning.

#### Intuisi Model Attention
- Sejauh ini kita telah menggunakan model sequence to sequence dengan encoder dan decoder. Terdapat teknik bernama _attention_ yang membuat model-model ini menjadi jauh lebih baik.
- Gagasan attention telah menjadi salah satu gagasan paling berpengaruh dalam deep learning. 
- Masalah pada sekuens panjang:
  - Diberikan model, input, dan output berikut.   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//63.png)
  - Encoder harus menghafalkan sekuens panjang ini ke dalam satu vektor, dan decoder harus memproses vektor tersebut untuk menghasilkan terjemahan.
  - Jika seorang manusia menerjemahkan kalimat ini, ia tidak akan membaca seluruh kalimat lalu menghafalkannya baru kemudian mencoba menerjemahkannya. Ia menerjemahkan sebagian demi sebagian.
  - Performa model ini menurun jika kalimatnya panjang.
  - Kita akan membahas model attention yang bekerja seperti manusia yang melihat bagian demi bagian pada satu waktu. Hal itu akan meningkatkan akurasi secara signifikan bahkan dengan sekuens yang lebih panjang:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//64.png)
    - Biru adalah model normal, sedangkan hijau adalah model dengan mekanisme attention.
- Pada bagian ini kita hanya akan memberikan beberapa intuisi tentang model attention dan di bagian berikutnya kita akan membahas detailnya.
- Awalnya model attention dikembangkan untuk penerjemahan mesin, namun kemudian aplikasi lain menggunakannya seperti computer vision dan arsitektur baru seperti Neural Turing machine.
- Model attention dijelaskan dalam makalah ini:
  - [Bahdanau et. al., 2014. Neural machine translation by jointly learning to align and translate](https://arxiv.org/abs/1409.0473)
- Sekarang untuk intuisinya:
  - Misalkan encoder kita adalah bidirectional RNN:
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//65.png)
  - Kita memberikan kalimat bahasa Prancis ke encoder dan encoder menghasilkan vektor yang merepresentasikan input.
  - Sekarang untuk menghasilkan kata pertama dalam bahasa Inggris yaitu "Jane", kita akan membuat RNN lain yaitu decoder.
  - Bobot attention (attention weights) digunakan untuk menentukan kata-kata mana yang dibutuhkan saat menghasilkan suatu kata. Jadi untuk menghasilkan "jane" kita akan melihat "jane", "visite", "l'Afrique"   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//66.png)
  - alpha<sup>\<1,1></sup>, alpha<sup>\<1,2></sup>, dan alpha<sup>\<1,3></sup> adalah bobot attention yang sedang digunakan.
  - Dengan demikian untuk menghasilkan kata apa pun akan terdapat sekumpulan bobot attention yang mengontrol kata-kata mana yang sedang kita perhatikan saat ini.   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//67.png)

#### Model Attention
- Mari kita formalkan intuisi dari bagian sebelumnya ke dalam detail persis mengenai bagaimana hal ini dapat diimplementasikan.
- Pertama kita akan memiliki bidirectional RNN (paling umum adalah LSTM) yang mengodekan bahasa Prancis:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//68.png)
- Untuk tujuan pembelajaran, mari kita asumsikan bahwa a<sup>\<t'></sup> akan mencakup aktivasi kedua arah pada time step t'.
- Kita akan memiliki unidirectional RNN untuk menghasilkan output menggunakan konteks `c` yang dihitung menggunakan bobot attention, yang menunjukkan seberapa banyak informasi yang perlu dilihat oleh output pada a<sup>\<t'></sup>   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//69.png)
- Jumlah dari bobot attention untuk setiap elemen dalam sekuens harus bernilai 1:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//70.png)
- Konteks `c` dihitung menggunakan persamaan ini:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//71.png)
- Mari kita lihat bagaimana kita dapat menghitung bobot attention:
  - Jadi alpha<sup>\<t, t'></sup> = jumlah perhatian yang harus diberikan oleh y<sup>\<t></sup> terhadap a<sup>\<t'></sup>
    - Seperti misalnya kita memberikan perhatian pada tiga kata pertama melalui alpha<sup>\<1,1></sup>, alpha<sup>\<1,2></sup>, alpha<sup>\<1,3></sup>
  - Kita akan menerapkan softmax pada bobot attention sehingga jumlahnya menjadi 1:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//72.png)
  - Sekarang kita perlu mengetahui cara menghitung e<sup>\<t, t'></sup>. Kita akan menghitung e menggunakan neural network kecil (biasanya 1-layer, karena kita harus sering menghitungnya):   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//73.png)
    - s<sup>\<t-1></sup> adalah hidden state dari RNN s, dan a<sup>\<t'></sup> adalah aktivasi dari bidirectional RNN lainnya. 
- Salah satu kekurangan algoritma ini adalah membutuhkan waktu kuadratik atau biaya komputasi kuadratik untuk dijalankan.
- Salah satu cara menyenangkan untuk melihat cara kerja attention adalah dengan memvisualisasikan bobot attention:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//74.png)


### Pengenalan Ucapan - Data Audio

#### Pengenalan Ucapan (Speech Recognition)
- Salah satu perkembangan paling menarik menggunakan model sequence-to-sequence adalah munculnya pengenalan ucapan (speech recognition) yang sangat akurat.
- Mari kita definisikan masalah pengenalan ucapan:
  - X: klip audio
  - Y: transkrip
  - Jika Anda memplot sebuah klip audio, tampilannya akan seperti ini:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//75.png)
    - Sumbu horizontal adalah waktu sedangkan sumbu vertikal adalah perubahan tekanan udara.
  - Apa sebenarnya rekaman audio itu? Sebuah mikrofon merekam variasi kecil pada tekanan udara seiring waktu, dan variasi kecil tekanan udara inilah yang ditangkap telinga Anda sebagai suara. Anda dapat menganggap rekaman audio sebagai daftar panjang angka yang mengukur perubahan tekanan udara kecil yang terdeteksi oleh mikrofon. Kita akan menggunakan audio yang di-sample pada 44100 Hz (atau 44100 Hertz). Ini berarti mikrofon memberi kita 44100 angka per detik. Dengan demikian, klip audio berdurasi 10 detik direpresentasikan oleh 441000 angka (= 10 * 44100).
  - Cukup sulit bekerja dengan representasi audio "mentah" (raw).
  - Karena bahkan telinga manusia pun tidak memproses bentuk gelombang mentah; telinga manusia dapat memproses berbagai frekuensi.
  - Terdapat langkah preprocessing yang umum untuk audio - menghasilkan spectrogram yang bekerja serupa dengan telinga manusia.   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//76.png)
    - Sumbu horizontal adalah waktu sedangkan sumbu vertikal adalah frekuensi. Intensitas warna yang berbeda menunjukkan jumlah energi - seberapa keras suara untuk berbagai frekuensi (telinga manusia melakukan langkah preprocessing yang sangat mirip).
  - Spectrogram dihitung dengan menggeser jendela (sliding window) di atas sinyal audio mentah, dan menghitung frekuensi yang paling aktif di setiap jendela menggunakan transformasi Fourier.
  - Pada masa lalu, sistem pengenalan ucapan dibangun menggunakan _fonem (phonemes)_ yang merupakan unit dasar suara yang dirancang secara manual. Para ahli bahasa dulu berhipotesis bahwa menuliskan audio dalam bentuk unit dasar suara bernama _fonem_ ini adalah cara terbaik untuk melakukan pengenalan ucapan.
  - End-to-end deep learning menemukan bahwa fonem tidak lagi dibutuhkan. Salah satu hal yang memungkinkan hal ini adalah tersedianya dataset audio yang besar.
  - Makalah riset memiliki sekitar 300 - 3000 jam data pelatihan, sementara sistem komersial terbaik saat ini dilatih dengan lebih dari 100.000 jam audio.
- Anda dapat membangun sistem pengenalan ucapan yang akurat menggunakan model attention yang telah kita jelaskan di bagian sebelumnya:   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//77.png)
- Salah satu metode yang tampak bekerja dengan baik adalah _CTC cost_ yang merupakan singkatan dari "Connectionist temporal classification".
  - Untuk menjelaskannya, katakanlah Y = "the quick brown fox"
  - Kita akan menggunakan RNN dengan struktur input dan output:   
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//78.png)
  - Catatan: ini adalah unidirectional RNN, tetapi dalam praktiknya digunakan bidirectional RNN.
  - Perhatikan bahwa jumlah input dan jumlah output di sini sama, tetapi pada masalah pengenalan ucapan, input X cenderung jauh lebih besar daripada output Y.
    - 10 detik audio pada 100Hz memberi kita X dengan bentuk (1000, ). Sepuluh detik ini tidak berisi 1000 karakter output.
  - Fungsi CTC cost memungkinkan RNN menghasilkan output seperti ini:
    - `ttt_h_eee<SPC>___<SPC>qqq___` - ini mencakup "the q".
    - Karakter _ adalah karakter khusus yang disebut "blank" dan `<SPC>` adalah untuk karakter "spasi".
    - Aturan dasar untuk CTC: gabungkan (collapse) karakter berulang yang tidak dipisahkan oleh "blank".
  - Jadi 19 karakter pada Y kita dapat dihasilkan ke dalam 1000 karakter output menggunakan CTC dan karakter blank khususnya.
  - Gagasan ini diambil dari makalah berikut:
    - [Graves et al., 2006. Connectionist Temporal Classification: Labeling unsegmented sequence data with recurrent neural networks](https://dl.acm.org/citation.cfm?id=1143891)
    - Gagasan makalah ini juga digunakan oleh DeepSpeech milik Baidu.
- Menggunakan model attention dan CTC cost keduanya dapat membantu Anda membangun sistem pengenalan ucapan yang akurat.

#### Deteksi Trigger Word
- Dengan berkembangnya pengenalan ucapan berbasis deep learning, ada banyak perangkat yang dapat dibangunkan dengan mengucapkan beberapa kata melalui suara Anda. Sistem ini disebut sistem trigger word detection.
- Misalnya, Alexa - perangkat pintar buatan Amazon - dapat menjawab panggilan Anda "Alexa, what time is it?" lalu Alexa akan merespons Anda.
- Sistem deteksi trigger word meliputi:  
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//79.png)
- Untuk saat ini, literatur deteksi trigger word masih terus berkembang sehingga sebenarnya belum ada satu algoritma tunggal yang disepakati secara universal untuk deteksi trigger word. Namun mari kita bahas salah satu algoritma yang dapat digunakan.
- Mari kita bangun model yang dapat menyelesaikan masalah ini:
  - X: klip audio
  - X telah melalui preprocessing dan fitur spectrogram telah dihasilkan dari X
    - X<sup>\<1></sup>, X<sup>\<2></sup>, ... , X<sup>\<t></sup>
  - Y akan berupa label 0 atau 1. 0 merepresentasikan bukan trigger word, sedangkan 1 adalah trigger word yang perlu kita deteksi.
  - Arsitektur modelnya bisa seperti ini:  
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//80.png)
    - Garis vertikal pada klip audio merepresentasikan momen tepat setelah trigger word diucapkan. Nilai yang bersesuaian dengan momen ini akan bernilai 1.
  - Salah satu kekurangan cara ini adalah menciptakan training set yang sangat tidak seimbang (imbalanced). Akan ada sangat banyak angka nol dan sedikit angka satu.
  - Sebuah trik untuk mengatasi ini adalah membuat output bernilai satu beberapa kali atau selama jangka waktu tetap tertentu sebelum kembali ke nol.  
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//81.png)  
    ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//85.png)


## Tambahan

### Model Attention Penerjemahan Mesin (Dari Notebook)

- Model ini dibangun dengan lapisan-lapisan keras (Keras layers).
- Model attention.   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//83.png)
  - Terdapat dua LSTM terpisah dalam model ini. Karena yang berada di bagian bawah gambar adalah Bi-directional LSTM dan muncul *sebelum* mekanisme attention, kita akan menyebutnya *pre-attention* Bi-LSTM. LSTM di bagian atas diagram muncul *setelah* mekanisme attention, sehingga kita akan menyebutnya *post-attention* LSTM. Pre-attention Bi-LSTM melewati $T_x$ time step; post-attention LSTM melewati $T_y$ time step. 
  - Post-attention LSTM meneruskan $s^{\langle t \rangle}, c^{\langle t \rangle}$ dari satu time step ke time step berikutnya. Dalam video kuliah, kita hanya menggunakan RNN dasar untuk sequence model pasca-aktivasi, sehingga state ditangkap oleh aktivasi output RNN $s^{\langle t\rangle}$. Namun karena kita menggunakan LSTM di sini, LSTM memiliki aktivasi output $s^{\langle t\rangle}$ sekaligus hidden cell state $c^{\langle t\rangle}$. Akan tetapi, tidak seperti contoh generasi teks sebelumnya (seperti Dinosaurus di minggu 1), pada model ini post-activation LSTM pada waktu $t$ tidak akan mengambil $y^{\langle t-1 \rangle}$ tertentu yang dihasilkan sebagai input; ia hanya mengambil $s^{\langle t\rangle}$ dan $c^{\langle t\rangle}$ sebagai input. Kita merancang model ini demikian, karena (tidak seperti generasi bahasa di mana karakter yang berdekatan sangat berkorelasi) tidak ada ketergantungan yang sekuat itu antara karakter sebelumnya dan karakter berikutnya pada format tanggal YYYY-MM-DD. 
- Apa yang dilakukan satu langkah "Attention" untuk menghitung variabel attention $\alpha^{\langle t, t' \rangle}$, yang digunakan untuk menghitung variabel konteks $context^{\langle t \rangle}$ bagi setiap timestep pada output ($t=1, \ldots, T_y$).   
  ![](https://raw.githubusercontent.com/ashishpatel26/DeepLearning.ai-Summary/master/5-%20Sequence%20Models/Images//84.png)
  - Diagram menggunakan node `RepeatVector` untuk menyalin nilai $s^{\langle t-1 \rangle}$ sebanyak $T_x$ kali, lalu `Concatenation` untuk menggabungkan $s^{\langle t-1 \rangle}$ dan $a^{\langle t \rangle}$ guna menghitung $e^{\langle t, t'}$, yang kemudian dilewatkan melalui softmax untuk menghitung $\alpha^{\langle t, t' \rangle}$.
