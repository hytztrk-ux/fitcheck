# fitcheck başvuru belgesi

[English](reference.md) | **Türkçe** · [README'ye dön](../README.tr.md)

- [Komutlar](#komutlar)
- [Genel seçenekler](#genel-seçenekler)
- [Sonuçlar](#sonuçlar)
- [Tahmin nasıl yapılır](#tahmin-nasıl-yapılır)
- [Donanım algılama](#donanım-algılama)
- [Katalog](#katalog)
- [bench ile hız ölçümü](#bench-ile-hız-ölçümü)
- [JSON çıktısı](#json-çıktısı)
- [Çıkış kodları](#çıkış-kodları)
- [Ortam değişkenleri](#ortam-değişkenleri)

## Komutlar

| Komut | Ne yapar |
|---|---|
| `fitcheck` | Donanımı algılar ve önerilen modelleri yazar: her aile ve ana kullanım amacı (sohbet, kod, akıl yürütme) için burada en iyi sonucu alan model. |
| `fitcheck list [METİN]` | Katalogdaki tüm modeller; önerilen nicemleme, bellek ve sonuçla birlikte. |
| `fitcheck why <MODEL>` | Bir modelin sonucunun arkasındaki hesap ve tüm nicemleme seviyelerinin tablosu. |
| `fitcheck hw` | Donanım raporu: neler algılandı, nereden geldi, neler algılanamadı. |
| `fitcheck bench` | Çalışan bir Ollama ya da OpenAI uyumlu sunucuda üretim hızını ölçer. |
| `fitcheck catalog path` | Kullanıcı kataloğu dosyasının nerede arandığını ve var olup olmadığını yazar. |
| `fitcheck catalog dump` | Yerleşik kataloğu yazar. |
| `fitcheck catalog check <DOSYA>` | Bir katalog dosyasını, yerleşik katalogla birleştirileceği şekilde doğrular ve tüm sorunları bir kerede bildirir. |

`MODEL` bir katalog kimliği (`llama3.1-8b`), bir Ollama etiketi (`llama3.1:8b`;
`:latest` yok sayılır) ya da tam ad (`"Llama 3.1 8B Instruct"`) olabilir;
büyük/küçük harf fark etmez. Bilinmeyen bir ad 1 koduyla çıkar ve benzer
kimlikleri önerir.

### `fitcheck list` seçenekleri

| Seçenek | Etkisi |
|---|---|
| `METİN` | Yalnızca kimliğinde ya da adında `METİN` geçen modeller. |
| `--family <A>` | Yalnızca bir aile: `llama`, `qwen`, `gemma`, `mistral`, `phi`, `deepseek`, `gpt-oss` ya da sizin dosyanızdan biri. |
| `--tag <E>` | Yalnızca bu etikete sahip modeller: `chat`, `code`, `reasoning`, `vision`, `moe`. |
| `--verdict <S>` | Yalnızca `gpu`, `partial`, `cpu` ya da `too-large`. |
| `--fits` | Yalnızca burada çalışan modeller (çok büyük dışındaki her sonuç). |
| `--min-params <B>`, `--max-params <B>` | Milyar cinsinden parametre aralığı (toplam parametre). |
| `--quant <N>` | Bir seviye seçmek yerine her modeli bu nicemlemeyle değerlendirir. Bu seviyeyi sunmayan modeller listelenmez. |
| `--sort <S>` | `catalog` (varsayılan), `size`, `memory`, `name` ya da `verdict`. |

Tabloda `PARAMETRE` sütunu, uzman karışımı modellerde `toplam/etkin` biçimindedir.
Çok büyük bir model için ne kadar uzakta olduğu görülsün diye en küçük
nicemleme seviyesi gösterilir.

### `fitcheck why` seçenekleri

`--quant <N>`, önerilen yerine bu nicemlemeyi açıklar. Verilmezse önerilen
seviye açıklanır; hiçbiri sığmıyorsa en küçüğü.

## Genel seçenekler

Bunlar her komutla çalışır.

| Seçenek | Varsayılan | Açıklama |
|---|---|---|
| `--ram <GiB>` | algılanan | Toplam RAM. Başka bir makine için "ya şöyle olsaydı" soruları için algılanan değerin yerine geçer. |
| `--vram <GiB>` | algılanan | Algılanan GPU'ların yerine bu boyutta tek bir GPU koyar. `--vram 0`, GPU yok demektir. |
| `--unified` | kapalı | Makineyi Apple Silicon gibi düşünür: tek bir bellek havuzu. `--vram` ile birlikte GPU'nun payını belirtir; verilmezse macOS varsayılanı kabul edilir. |
| `--ctx <TOKEN>` | `8192` | Planlanan bağlam uzunluğu. Modelin kendi üst sınırı bunu kısıtlar. |
| `--kv-cache <TÜR>` | `f16` | KV önbelleği türü: `f16` (değer başına 2 bayt), `q8_0` (1,0625) ya da `q4_0` (0,5625); llama.cpp'nin `--cache-type-k/v` seçeneklerindeki gibi. |
| `--catalog <DOSYA>` | – | Kullanıcı kataloğu yerine bu dosyayı yerleşik katalogla birleştirir. |
| `--builtin-only` | kapalı | Kullanıcı kataloğu dosyasını yok sayar. |
| `--lang <en\|tr>` | ortamdan | Çıktı dili. |
| `--json` | kapalı | Metin yerine JSON. |
| `--no-color` | kapalı | Renk yok. Çıktı bir terminal değilse ya da `NO_COLOR` tanımlıysa renkler zaten kapalıdır. |

Birimler hakkında: tüm boyutlar GiB (1024³ bayt) cinsindendir. RAM ve video
belleği de böyle satılır; "16 GB"lık bir makine `--ram 16` demektir.

## Sonuçlar

| Sonuç | Anlamı |
|---|---|
| **GPU** | Ağırlıklar, KV önbelleği ve ek yük GPU bütçesine sığar. Modeli çalıştırmanın en hızlı yolu. |
| **kısmi, %N GPU'da** | KV önbelleği, ek yük ve ağırlıkların %N'si GPU'ya sığar; ağırlıkların geri kalanı RAM'den CPU ile çalışır. Çalışır, ama hızı CPU tarafı belirler. |
| **yalnız CPU** | Kullanılabilir GPU yok ya da GPU belleği o kadar az ki ağırlıkların %10'undan azı sığar; model RAM'den çalışır. |
| **çok büyük** | GPU ve RAM birlikte kullanılsa bile sığmaz. |
| **(sınırda)** | Bir sığma, dayandığı belleğin (GPU sonucu için GPU bütçesi, diğerlerinde RAM bütçesi) %90'ından fazlasını kullanıyorsa ya da şu an boş olandan fazla RAM gerektiriyorsa eklenir. Başka programlar, daha uzun bir bağlam ya da farklı bir çalıştırıcı sınırı aşmasına yol açabilir. |

## Tahmin nasıl yapılır

### Her model ve nicemleme için

```text
ağırlıklar    = parametre × bit / 8
KV önbelleği  = katman × kv_değerleri × bağlam × değer_başına_bayt
ek yük        = overhead_gib + overhead_fraction × (ağırlıklar + KV önbelleği)
toplam        = ağırlıklar + KV önbelleği + ek yük
```

- `parametre` toplam parametre sayısıdır. Uzman karışımı modellerde tüm
  uzmanlar bellekte olmalıdır; bu yüzden etkin parametre değil toplam sayılır.
- `bit`, nicemleme seviyesinin ağırlık başına etkin bit değeridir (aşağıdaki
  tablo).
- `kv_değerleri`, katman ve token başına önbelleğe alınan K ve V değerlerinin
  sayısıdır: standart ve gruplanmış sorgulu (grouped-query) dikkatte
  `2 × kv_heads × head_dim`, ya da katalogda doğrudan verilen bir değer
  (DeepSeek-R1: 576, sıkıştırılmış latent önbelleği).
- `bağlam`, modelin üst sınırıyla kısıtlanmış `--ctx` değeridir.
- `değer_başına_bayt` f16 önbellek için 2, q8_0 için 1,0625, q4_0 için 0,5625'tir.
- `overhead_gib` (0,5) ve `overhead_fraction` (0,05), çalıştırıcının
  CUDA/ROCm/Metal bağlamını, hesaplama arabelleklerini ve ayırıcı payını temsil
  eder. Belirli bir çalıştırıcının ölçümü değil, bir pratik kuraldır.

Örnek: Q4_K_M ile, 8192 token bağlamlı Llama 3.1 8B:

```text
ağırlıklar    8,03 × 10⁹ × 4,85 / 8                         = 4,53 GiB
KV önbelleği  32 katman × 2048 değer × 8192 token × 2 bayt  = 1,00 GiB
ek yük        0,50 GiB + %5 × (4,53 + 1,00) GiB             = 0,78 GiB
toplam                                                      = 6,31 GiB
```

### Nicemleme seviyeleri

| Ad | Ağırlık başına bit | Kalite etiketi |
|---|---|---|
| `Q2_K` | 3,0 | düşük (low) |
| `Q3_K_M` | 3,9 | düşük (low) |
| `MXFP4` | 4,25 | iyi (good; yalnızca bunu listeleyen modeller için: gpt-oss) |
| `Q4_0` | 4,5 | orta (ok) |
| `Q4_K_M` | 4,85 | iyi (good) |
| `Q5_K_M` | 5,7 | yüksek (high) |
| `Q6_K` | 6,6 | yüksek (high) |
| `Q8_0` | 8,5 | kayıpsıza yakın (near-lossless) |
| `F16` | 16,0 | orijinal (original) |

Bunlar, llama.cpp'nin daha yüksek hassasiyette tuttuğu tensörler dahil, GGUF
dosyalarının tamamı için etkin değerlerdir. `Q8_0`, `Q4_0` ve `F16` blok
düzenlerinden çıkar; K-quant karışımları modelden modele biraz değişir ve
tabloda tipik değerler kullanılır. Kalite etiketleri kaba bir rehberdir,
ölçüm değildir.

### Bütçe

```text
RAM bütçesi = RAM − max(os_reserve_gib, os_reserve_fraction × RAM)        (2 GiB, %10)
GPU bütçesi = Σ (video belleği − vram_reserve_gib), kullanılabilir GPU'lar  (her biri 0,5 GiB)
```

- Linux'ta RAM'den düşük bir konteyner bellek sınırı (cgroup v1 ya da v2)
  RAM'in yerine geçer.
- 2 GiB'tan az ayrılmış belleği olan GPU'lar tümleşik grafik sayılır ve
  kullanılmaz.
- Birden çok kullanılabilir GPU varsa bellekleri toplanır.
- Apple Silicon'da (birleşik bellek) GPU bütçesi, macOS'un GPU'ya izin
  verdiği paydır (en fazla RAM bütçesi kadar) ve her şey RAM'den düşülür.
  fitcheck, ayarlıysa `iogpu.wired_limit_mb` değerini okur; değilse 36 GiB'a
  kadar olan makinelerde belleğin yaklaşık üçte ikisini, daha büyüklerde
  dörtte üçünü varsayar. Bu, Metal'in önerilen çalışma kümesi boyutunun
  yaklaşık değeridir.

### Sonuç

1. `toplam ≤ GPU bütçesi`: **GPU**.
2. Değilse ve GPU varsa: önce KV önbelleği ve ek yük GPU'ya yerleştirilir,
   sonra ağırlıklardan sığabilen en büyük pay. Bu pay en az %10 ise ve
   kalanı RAM bütçesine sığıyorsa: **kısmi**.
3. Değilse, `toplam ≤ RAM bütçesi` ise: **yalnız CPU**. (Birleşik bellekte:
   toplam RAM bütçesine sığıp GPU payına sığmıyorsa kısmidir.)
4. Hiçbiri değilse: **çok büyük**.

### Önerilen nicemleme

1. Yalnızca çalışan nicemleme seviyeleri değerlendirilir. İyi, yüksek ya da
   kayıpsıza yakın etiketliler önce gelir; orta ve düşük yalnızca bunlardan
   hiçbiri çalışmıyorsa; nicemlenmemiş orijinal ise en son çare olarak.
2. En iyi sonuç kazanır (GPU, sonra kısmi, sonra CPU) ve rahat bir sığma,
   sınırda olanı geçer.
3. GPU'da, sığan en yüksek kalite. Kısmi yüklemede ya da CPU'da, tercih
   edilenlerin en küçüğü; çünkü orada token başına her fazla bayt hızdan
   götürür.

Varsayılan görünüm ardından aile ve ana kullanım amacı (ilk etiket) başına
bir model tutar: en iyi sonuç, sonra yedek yerine önerilen kalite, sonra
sınırda yerine rahat bir sığma, sonra daha büyük model.

### Hız

Bir token üretmek, etkin ağırlıkların (kabaca) her birini bir kez okumak
demektir; dolayısıyla

```text
saniyedeki token ≤ bellek bant genişliği / (etkin parametre × bit / 8)
```

`fitcheck why` token başına baytı yazar. Bant genişliğini tahmin etmez:
gerçek hız çalıştırıcıya, batch boyutuna ve bölünmüş bir modelin nasıl
paylaştırıldığına da bağlıdır. `fitcheck bench` kullanın.

## Donanım algılama

Algılama bir bütün olarak hiçbir zaman başarısız olmaz: bulunamayan şeyler
`fitcheck hw` içinde "Algılanamayanlar ve bilinmesi gerekenler" başlığında,
sonucun okunuşunu değiştiriyorsa varsayılan görünümde `ipucu:` satırları
olarak bildirilir.

| | Linux | macOS | Windows |
|---|---|---|---|
| Toplam / kullanılabilir RAM | `/proc/meminfo` (MemTotal, MemAvailable), cgroup `memory.max` | `sysctl hw.memsize`, `vm_stat` (boş + etkin olmayan + spekülatif + temizlenebilir sayfalar) | `GlobalMemoryStatusEx` |
| CPU modeli | `/proc/cpuinfo`, yedek olarak `lscpu` (ARM) | `sysctl machdep.cpu.brand_string` | `reg query ...\CentralProcessor\0 /v ProcessorNameString` |
| Fiziksel çekirdekler | `/proc/cpuinfo` içindeki farklı (physical id, core id) çiftleri | `sysctl hw.physicalcpu` | algılanmaz |
| SIMD özellikleri | Çalışma anında CPU özellik algılama (x86-64: SSE4.2, AVX, AVX2, FMA, F16C, AVX-512F/BW/VNNI; ARM64: NEON, FP16, dot product, I8MM, SVE) | aynı | aynı |
| NVIDIA GPU'lar | `nvidia-smi --query-gpu=...` | – | `nvidia-smi` |
| Diğer GPU'lar | `/sys/class/drm/card*/device` (üretici, `mem_info_vram_total`), adlar `lspci -mm` ile | Apple Silicon: birleşik bellek; Intel Mac'ler: `system_profiler SPDisplaysDataType -json` | kayıt defterindeki görüntü bağdaştırıcısı sınıfı (`HardwareInformation.qwMemorySize`) |

Notlar:

- Yardımcı programlar bir zaman aşımıyla çalıştırılır (8 sn; `system_profiler`
  için 20 sn).
- `nvidia-smi` kurulu ama hata veriyorsa hata gösterilir ve NVIDIA GPU'lar
  eksik olabilir; `--vram` verin.
- Intel Mac'lerde GPU listelenir, ama yaygın yerel çalıştırıcılar onu
  hızlandırma için kullanmadığından tahmin CPU'ya göre yapılır.
- AVX2'siz x86-64 işlemcilerde fitcheck, CPU ile çıkarımın yavaş olacağı ve
  bazı hazır derlenmiş çalıştırıcıların açılmayacağı konusunda uyarır.
- `FITCHECK_NVIDIA_SMI`, `PATH` üzerinde olmayan bir `nvidia-smi`'yi gösterebilir.

## Katalog

Yerleşik katalog, programın içine gömülü bir TOML dosyasıdır (kaynak kodda
`catalog/models.toml`). Sürüm hazırlandığı tarihte yerleşmiş açık ağırlıklı
modellerin bir anlık görüntüsüdür ve zamanla eskir.

### Kendi katalog dosyanız

fitcheck, yerleşik katalogla bir dosya daha birleştirir:

- `--catalog DOSYA` (ya da `FITCHECK_CATALOG`) ile verilen dosya, yoksa
- kullanıcı kataloğu: Linux'ta `$XDG_CONFIG_HOME/fitcheck/catalog.toml`
  (genellikle `~/.config/fitcheck/catalog.toml`), macOS'ta
  `~/Library/Application Support/fitcheck/catalog.toml`, Windows'ta
  `%APPDATA%\fitcheck\catalog.toml`. `fitcheck catalog path` bunu yazar.

Birleştirme anahtara göre yapılır: var olan bir `id`'ye sahip `[[model]]`
yerleşik kaydın yerine geçer, yeni bir `id` eklenir; `[[quant]]` için de
`name`'e göre aynısı geçerlidir; `[estimate]` altındaki anahtarlar tek tek
geçersiz kılar. Bilinmeyen anahtarlar hatadır, böylece yazım hataları
yakalanır. Geçersiz bir dosya fitcheck'i 2 çıkış koduyla ve tüm sorunların
listesiyle durdurur; `fitcheck catalog check DOSYA` aynı listeyi gösterir.

[`catalog.example.toml`](../catalog.example.toml) açıklamalı bir örnektir.

### Model alanları

| Anahtar | Zorunlu | Açıklama |
|---|---|---|
| `id` | evet | Küçük harf, rakam, `-`, `.`, `_`. Komut satırında kullanılır. |
| `name` | evet | Görünen ad. |
| `family` | evet | `--family` ve varsayılan görünümde gruplama için kullanılır. |
| `params_b` | evet | Milyar cinsinden toplam parametre. |
| `active_params_b` | MoE için | Milyar cinsinden token başına kullanılan parametre. |
| `context` | evet | Token cinsinden en büyük bağlam uzunluğu (`max_position_embeddings`). |
| `layers` | evet | `num_hidden_layers`. |
| `kv_heads` | evet¹ | `num_key_value_heads` (gruplanmış sorgulu dikkat yoksa `num_attention_heads`). |
| `head_dim` | evet¹ | `head_dim` ya da `hidden_size / num_attention_heads`. |
| `kv_values_per_layer` | ¹ | Diğer dikkat türleri için katman ve token başına önbelleğe alınan K ve V değeri sayısı. |
| `vendor`, `license`, `released` | hayır | `fitcheck why` gösterir. `released` biçimi `YYYY-AA`. |
| `tags` | hayır | İlk etiket, varsayılan görünüm için "ana kullanım amacı"dır. |
| `ollama` | hayır | Ollama etiketi; model adı olarak da kabul edilir. |
| `quants` | hayır | Bu model için değerlendirilecek nicemleme seviyelerini kısıtlar. |
| `note` | hayır | `fitcheck why` gösterir. |

¹ Ya `kv_heads` ve `head_dim`, ya da `kv_values_per_layer`.

Bu değerlerin çoğu, modelin sayfasındaki `config.json` dosyasındadır.

### Nicemleme alanları

`name`, `bits` (ağırlık başına etkin bit, 0,5 ile 32 arası), `quality`
(`low`, `ok`, `good`, `high`, `near-lossless` ya da `original`) ve isteğe
bağlı olarak, yalnızca kendisini `quants` içinde anan modellere uygulanan
bir seviye için `only_listed = true`.

### Tahmin alanları

`overhead_gib`, `overhead_fraction`, `os_reserve_gib`, `os_reserve_fraction`,
`vram_reserve_gib`; [bütçe](#bütçe) bölümünde açıklandığı gibi.

## bench ile hız ölçümü

```sh
fitcheck bench -m llama3.2:3b                        # varsayılan portta Ollama
fitcheck bench --url http://127.0.0.1:8080           # llama.cpp'nin llama-server'ı
fitcheck bench --url http://127.0.0.1:1234 -m qwen3-8b   # LM Studio
```

`--url` verilmezse fitcheck sırasıyla `http://127.0.0.1:11434` (Ollama),
`:8080` (llama.cpp sunucusu) ve `:1234` (LM Studio) adreslerini dener. API'yi
önce `/api/tags` (Ollama), sonra `/v1/models` (OpenAI uyumlu) adresine sorarak
anlar; `--api ollama|openai` bu adımı atlar. Sunucuda tek bir model varsa
`--model` gerekmez. Etiketsiz Ollama adları `:latest` ile eşleşir.

Ne olur:

1. En fazla 8 token üreten bir ısınma isteği; bu, çalıştırıcının modeli
   yüklemesini de sağlar (`--no-warmup` bunu atlar). Ollama yükleme süresini
   bildirir; bu süre gösterilir.
2. Aynı istemle, her biri `--max-tokens` (varsayılan 128) token isteyen
   `--runs` (varsayılan 3) akışlı istek. Ollama için `num_predict` ile
   `/api/generate`; diğer sunucular için `max_tokens` ve
   `stream_options.include_usage` ile `/v1/chat/completions` kullanılır.
3. Denemelerin ortancası bildirilir.

| Değer | Nasıl ölçülür |
|---|---|
| ilk tokene kadar geçen süre | İsteğin gönderilmesinden akışla gelen ilk metne (akıl yürütme metni dahil) kadar. İstem işlemeyi ve ısınma yoksa model yüklemeyi içerir. |
| üretim | Sunucu bildiriyorsa kendi değeri (Ollama: `eval_count / eval_duration`; llama.cpp: `timings.predicted_per_second`). Bildirmiyorsa fitcheck ölçer: ilkinden sonraki tokenler, akıştaki ilk ve son token arasındaki süreye bölünür. |
| token sayısı | Sunucunun sayısı (`eval_count`, `usage.completion_tokens`, `timings.predicted_n`); hiçbiri yoksa akışla gelen parçaların sayısı; bunlar genellikle, ama her zaman değil, birer tokendir. Çıktı hangisinin geçerli olduğunu söyler. |
| istem işleme | Yalnızca sunucu bildiriyorsa (Ollama, llama.cpp). |

Diğer seçenekler: `--prompt`, istek başına `--timeout <saniye>` (varsayılan
300), bearer token isteyen sunucular için `--api-key` / `FITCHECK_API_KEY`.

Sınırlar: yalnızca düz HTTP (yerel çalıştırıcılar TLS kullanmaz); proxy ortam
değişkenleri yok sayılır; yönlendirmeler izlenmez. Ölçüm, gerçek
çalıştırıcılarla değil, yerel sahte sunucularla test edildi.

## JSON çıktısı

`--json` ile her komut standart çıktıya tek bir JSON belgesi yazar.
Anahtarlar İngilizcedir ve bir ana sürüm içinde değişmez; boyutlar bayt
cinsindendir. Hatalar yine metin olarak standart hataya gider ve çıkış kodu
sıfırdan farklıdır. `bench` için ilerleme satırları standart hataya gider,
böylece standart çıktı geçerli JSON olarak kalır.

| Komut | Üst düzey anahtarlar |
|---|---|
| `fitcheck` | `fitcheck` (sürüm), `hardware`, `budget`, `settings`, `counts`, `recommended` |
| `list` | `budget`, `settings`, `quant`, `models` |
| `why` | `model`, `settings`, `budget`, `estimate_params`, `recommended_quant`, `focus`, `estimates` |
| `hw` | `hardware`, `budget`, `settings` |
| `bench` | `url`, `api`, `model`, `prompt_chars`, `max_tokens`, `warmup`, `runs`, `median_gen_tps`, `median_ttft_ms`, `median_prompt_tps` |
| `catalog path` / `check` | `path`, `exists` / `ok`, `models`, `quants` |

Değerlendirilmiş bir modelde (`recommended[]`, `models[]`) `id`, `name`,
`family`, `params_b`, `active_params_b`, `max_context`, `ollama`, `tags`,
`verdict` (`gpu`, `partial`, `cpu`, `too_large`), `best` (önerilen tahmin
ya da `null`) ve `estimates` bulunur. Bir tahminde `quant`, `bits`,
`quality`, `ctx`, `weights_bytes`, `kv_bytes`, `overhead_bytes`,
`total_bytes`, `verdict`, `gpu_share`, `vram_bytes`, `ram_bytes`, `tight`
(`little_headroom` ya da `exceeds_available`; sınırda değilse yer almaz) ve
`bytes_per_token` bulunur.

`hardware.notes[]` kayıtlarında bir `code` (örneğin `no_gpu_found`,
`vram_unknown`, `nvidia_smi_failed`, `container_limit`, `no_avx2`), varsa
ayrıntılar ve çıktı dilinde bir `message` bulunur.

## Çıkış kodları

| Kod | Anlamı |
|---|---|
| `0` | Başarılı. Hiçbir model sığmadığında da: bu bir cevaptır, hata değil. |
| `1` | Bir şey yapılamadı: RAM algılanamadı (`--ram` verin), model katalogda ya da sunucuda yok, sunucuya ulaşılamadı ya da sunucu hata döndürdü. |
| `2` | Geçersiz kullanım (bilinmeyen seçenek ya da değer) veya geçersiz bir katalog dosyası. |

## Ortam değişkenleri

| Değişken | Etkisi |
|---|---|
| `FITCHECK_LANG` | `en` ya da `tr`; `LC_ALL`, `LC_MESSAGES` ve `LANG`'ın önüne geçer. `--lang` bunun da önüne geçer. |
| `LC_ALL`, `LC_MESSAGES`, `LANG` | Tanımlı olan ilki `tr` ile başlıyorsa Türkçe, değilse İngilizce seçilir. |
| `FITCHECK_CATALOG` | `--catalog` ile aynı. |
| `FITCHECK_API_KEY` | `bench --api-key` ile aynı. |
| `FITCHECK_NVIDIA_SMI` | `nvidia-smi` programının yolu. |
| `NO_COLOR` | Renkleri kapatır. |
| `XDG_CONFIG_HOME`, `HOME`, `APPDATA` | Kullanıcı kataloğunun arandığı yer. |
