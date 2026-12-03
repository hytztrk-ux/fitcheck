<p align="center">
  <img src="assets/banner.svg" alt="fitcheck: bu makinede hangi yerel yapay zekâ modelleri çalışır?" width="820">
</p>

<p align="center">
  Bu makinede hangi yerel yapay zekâ modellerinin, hangi nicemleme seviyesiyle çalışacağını ve gerçekte ne kadar hızlı olduklarını söyleyen tek bir komut.
</p>

<p align="center">
  <a href="https://github.com/hytztrk-ux/fitcheck/actions/workflows/ci.yml"><img src="https://github.com/hytztrk-ux/fitcheck/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/lisans-MIT-blue.svg" alt="Lisans: MIT"></a>
  <img src="https://img.shields.io/badge/rust-1.88%2B-orange.svg" alt="Rust 1.88+">
  <img src="https://img.shields.io/badge/platform-Linux%20%7C%20macOS%20%7C%20Windows-lightgrey.svg" alt="Platformlar: Linux, macOS, Windows">
</p>

<p align="center">
  <a href="README.md">English</a> · <b>Türkçe</b> · <a href="README.zh-CN.md">简体中文</a>
</p>

---

Dil modellerini kendi bilgisayarınızda çalıştırmaya yeni başladıysanız ilk
soru genellikle "bunlardan hangisi benim bilgisayarımda çalışır?" olur. Dürüst
cevap, çoğu insanın daha önce bakmak zorunda kalmadığı sayılara bağlıdır:
ne kadar RAM ve video belleği olduğu, bir nicemleme seviyesinin ağırlık başına
kaç bit kullandığı, bağlam penceresinin ne kadar bellek istediği. fitcheck,
çalıştığı makinenin RAM'ini, CPU'sunu ve GPU'sunu okur, bunları açık ağırlıklı
modellerden oluşan bir katalogla karşılaştırır ve her model için GPU'da mı
çalışacağını, GPU ile RAM arasında mı bölüneceğini, yalnızca CPU'da mı
çalışacağını yoksa hiç sığmayacağını, sığan en iyi nicemleme seviyesiyle
birlikte söyler. `fitcheck why <model>` hesabın kendisini gösterir; hiçbir şey
kara kutu değildir. Bir model seçtiğinizde `fitcheck bench`, onun gerçek hızını
Ollama, llama.cpp sunucusu ya da LM Studio üzerinde ölçer.

<p align="center">
  <img src="assets/cli-summary-tr.svg" alt="GPU'suz bir makinede fitcheck çıktısı: algılanan RAM ve CPU, nicemleme, bellek ve sonuçla birlikte önerilen yedi modelin tablosu" width="760">
</p>

<p align="center"><sub>Release derlemesinin, geliştirildiği makinedeki gerçek çıktısı: 2 çekirdekli,
7,8 GiB RAM'li, GPU'suz bir sanal makine. İngilizce çıktının görüntüleri
<a href="README.md">İngilizce README</a>'de.</sub></p>

`--ram` ve `--vram`, başka bir makine için "ya şöyle olsaydı" sorusunu
cevaplar; örneğin 32 GiB RAM'li ve 12 GiB ekran kartlı bir masaüstü için:

<p align="center">
  <img src="assets/cli-whatif-tr.svg" alt="fitcheck --ram 32 --vram 12 çıktısı: GPU'da çalışan modeller ve GPU ile RAM arasında bölünen bir model" width="760">
</p>

## Hızlı başlangıç

Bugün kurmanın yolu kaynak koddan derlemektir (Rust 1.88 veya üstü). Linux,
macOS ve Windows için hazır derlenmiş dosyalar [Releases sayfasında](https://github.com/hytztrk-ux/fitcheck/releases).

```sh
cargo install --git https://github.com/hytztrk-ux/fitcheck --locked

fitcheck                     # bu makinede ne çalışır
fitcheck hw                  # neler algılandı, neler algılanamadı
fitcheck list --fits         # burada çalışan tüm modeller
fitcheck why qwen3:8b        # tek bir modelin hesabı
fitcheck bench -m qwen3:8b   # gerçek hız (Ollama çalışırken)
```

Model adı olarak katalog kimliği (`qwen3-8b`), Ollama etiketi (`qwen3:8b`)
ya da tam ad kullanılabilir. Her komut `--json` kabul eder; `--lang tr`
çıktıyı Türkçeye çevirir (`LANG` ortam değişkeni `tr` ile başlıyorsa Türkçe
kendiliğinden seçilir).

## Neler yapar

- **Ek yazılım gerektirmeyen donanım algılama:** toplam ve kullanılabilir RAM
  (Linux'ta konteyner bellek sınırı dahil), CPU modeli, çekirdekleri ve CPU ile
  çıkarımda önemli olan SIMD özellikleri (AVX2, AVX-512, NEON, ...), video
  bellekleriyle birlikte GPU'lar: NVIDIA için `nvidia-smi`, Linux'ta AMD ve
  Intel için `/sys`, Windows'ta kayıt defteri, Apple Silicon'da birleşik
  bellek. Algılanamayan her şey açıkça söylenir ve `--ram` ya da `--vram`
  kullanmanız önerilir.
- **Programın içine gömülü bir model kataloğu:** Llama, Qwen, Gemma, Mistral,
  Phi, DeepSeek-R1 ve gpt-oss ailelerinden, uzman karışımı (mixture of experts)
  modeller dahil 50 kayıt; parametre sayısı, dikkat (attention) yapısı, bağlam
  uzunluğu, lisans ve Ollama etiketiyle. Kendi dosyanız kayıt ekler ya da
  değiştirir.
- **Şeffaf bir bellek tahmini:** ağırlıklar parametre × ağırlık başına bit
  ile, KV önbelleği modelin katman ve dikkat başlığı sayısından, kullanmayı
  düşündüğünüz bağlam için hesaplanır; üzerine çalıştırıcının ek yükü eklenir.
  Hiçbir dosya boyutu saklanmaz; her şey hesaplanır ve `fitcheck why` ile
  gösterilir.
- **Sonuçlar:** GPU'da çalışır, kısmi yükleme (GPU'daki pay ile), yalnız CPU
  ya da çok büyük; bir sığma, dayandığı belleğin %90'ından fazlasını ya da şu
  an boş olandan fazla RAM'i kullanıyorsa ayrıca "sınırda" uyarısı. fitcheck
  her model için önereceği nicemleme seviyesini seçer.
- **Hız ölçümü:** `fitcheck bench`, çalışan bir Ollama ya da OpenAI uyumlu
  sunucudan birkaç üretimi akış olarak alır; saniyedeki token sayısını, ilk
  tokene kadar geçen süreyi ve istem işleme hızını bildirir. Sunucu kendi
  istatistiklerini veriyorsa onları tercih eder.
- "Ya şöyle olsaydı" kipi (`--ram`, `--vram`, `--unified`), istenen bağlam
  uzunluğu (`--ctx`), nicemlenmiş KV önbelleği (`--kv-cache q8_0`), `list`
  için filtreler, JSON çıktısı, İngilizce ve Türkçe.

`fitcheck why`, bir sonucun nereden geldiğini gösterir; burada 16 GiB RAM'li
ve 8 GiB ekran kartlı bir makinede Llama 3.1 8B için:

<p align="center">
  <img src="assets/cli-why-tr.svg" alt="fitcheck why llama3.1:8b --ram 16 --vram 8 çıktısı: ağırlıklar, KV önbelleği ve ek yük formülleri, makinenin bütçeleri, sonuç ve tüm nicemleme seviyelerinin tablosu" width="760">
</p>

## Nasıl çalışır

```mermaid
flowchart LR
    hw[RAM, CPU, GPU<br/>/proc, sysfs, nvidia-smi,<br/>sysctl, kayıt defteri] --> budget[Bellek bütçesi<br/>işletim sistemi ve sürücü payı düşülür]
    cat[Model kataloğu<br/>yerleşik TOML + sizin dosyanız] --> est[Her nicemleme için tahmin<br/>ağırlıklar + KV önbelleği + ek yük]
    budget --> verdict[Sonuç<br/>GPU / kısmi / CPU / çok büyük]
    est --> verdict
    verdict --> out[Tablo, why, JSON]
    run[Çalışan çalıştırıcı<br/>Ollama, llama.cpp, LM Studio] --> bench[bench<br/>token/sn, ilk tokene kadar süre]
```

Her model ve nicemleme seviyesi için:

```text
ağırlıklar    = parametre × ağırlık başına bit / 8
KV önbelleği  = katman × (2 × KV başlığı × başlık boyutu) × bağlam × değer başına bayt
ek yük        = 0,5 GiB + (ağırlıklar + KV önbelleği) × %5
toplam        = ağırlıklar + KV önbelleği + ek yük
```

Bütçe, GPU belleğinden kart başına 0,5 GiB, RAM'den ise 2 GiB ya da %10
(hangisi büyükse) düşülerek bulunur. Apple Silicon'da GPU, birleşik belleğin
36 GiB'a kadar olan makinelerde yaklaşık üçte ikisini, daha büyüklerde
dörtte üçünü kullanabilir (macOS varsayılanının yaklaşık değeri). Toplamı GPU
bütçesine sığan model GPU'da çalışır; sığmıyorsa sığabildiği kadar katman
GPU'ya, kalanı RAM'e gider; kullanılabilir GPU yoksa RAM'den çalışır.
Nicemleme seviyelerinin bit değerleri, ek yük ve paylar katalog dosyasındadır
ve değiştirilebilir. Önerilen nicemlemenin nasıl seçildiği dahil ayrıntılar
[docs/reference.tr.md](docs/reference.tr.md#tahmin-nasıl-yapılır) içinde.

fitcheck hız tahmini yapmaz. Bir token üretmek, etkin ağırlıkların kabaca
hepsini bir kez okumayı gerektirir; bu yüzden hız, bellek bant genişliğinin
token başına okunan bayta bölümüyle sınırlıdır. `fitcheck why` bu boyutu
yazar, ama makinenin bant genişliği, çalıştırıcı ve ayarları gerisini
belirler. Güvenilir tek sayı ölçülmüş olandır; `fitcheck bench` bunun için
var.

## Yaygın seçeneklerle karşılaştırma

| | fitcheck | Pratik kural ("dosya boyutu artı biraz") | Çevrimiçi VRAM hesaplayıcıları | İndirip denemek |
|---|---|---|---|---|
| Gerçek donanımınızı kullanır | Evet, algılar | Siz bakarsınız | Siz girersiniz | Evet |
| Bağlam ve KV önbelleği | Her model için dikkat yapısından hesaplanır | Genellikle hesaba katılmaz | Çoğu zaman dahil | Çökme ya da yavaşlama olarak ortaya çıkar |
| Hesabı gösterir | Evet, `fitcheck why` | Geçerli değil | Değişir | Hayır |
| Gerçek hız | Kendi çalıştırıcınızda `bench` ile ölçülür | Hayır | Varsa tahmini | Evet, indirdikten sonra |
| Model kapsamı | Bir anlık görüntü katalog, dosyayla genişletilebilir | Her model | Genellikle güncel | Her model |
| Çevrimdışı çalışır | Evet | Evet | Hayır | İndirdikten sonra |

Web'deki bir hesaplayıcı genellikle yerleşik katalogdan daha yeni modelleri
bilir; bir modeli indirmek de her durumda son sınavdır. fitcheck bundan
önceki adım içindir: makinenin kendisinden gelen, hızlı ve açıklanabilir bir
cevap.

## Ölçülen değerler

Bu derlemede, geliştirildiği makinede ölçüldü (Linux x86_64, glibc,
2 çekirdek, GPU yok). Bunlar ölçümdür, garanti değildir.

| | |
|---|---|
| Release derlemesi (`target/release/fitcheck`, strip edilmiş) | 1,4 MiB (1 434 160 bayt) |
| `fitcheck` başlangıçtan çıkışa, 20 çalıştırmanın ortancası | 2,1 ms |
| Test takımı (`cargo test`) | 91 test |

Süre, programı çıktısı atılarak 20 kez başlatan bir betikle ölçüldü;
algılamayı ve 50 modelin tamamının değerlendirilmesini kapsar. NVIDIA
GPU'lu bir makinede `nvidia-smi`'nin kendisi ek süre alır, Intel Mac'lerde
`system_profiler` belirgin biçimde daha uzun sürer; fitcheck onları bir zaman
aşımıyla bekler.

## Belgeler

Tam başvuru belgesi [docs/reference.tr.md](docs/reference.tr.md) içinde: tüm
komutlar ve seçenekler, tahmin ve varsayımları, her işletim sisteminde neyin
algılandığı, katalog biçimi, ölçüm, JSON çıktısı, çıkış kodları ve ortam
değişkenleri. Açıklamalı bir kullanıcı kataloğu örneği
[`catalog.example.toml`](catalog.example.toml) dosyasında.

### Katalog bir anlık görüntüdür

Yerleşik katalog, bu sürüm hazırlanırken yerleşmiş olan modelleri listeler.
Daha yeni modeller eksiktir; Ollama etiketleri de o tarihteki kütüphaneyi
yansıtır. Bir model eklemek, modelin `config.json` dosyasından birkaç satır
(parametre sayısı, katman, KV başlığı, başlık boyutu, bağlam uzunluğu) alır:

```sh
fitcheck catalog path        # kendi katalog dosyanızın yeri
fitcheck catalog dump        # başlangıç noktası olarak yerleşik katalog
fitcheck catalog check benim.toml
```

Dosyanızdaki, var olan bir kimliğe sahip kayıtlar yerleşik olanların yerini
alır; yeni kimlikler eklenir. Bkz. [başvuru belgesindeki katalog bölümü](docs/reference.tr.md#katalog).
Yerleşik katalog için düzeltmeler ve yeni modeller, modelin `config.json`
bağlantısıyla birlikte pull request olarak memnuniyetle karşılanır.

## Sınırlamalar

- **Tahminler tahmindir.** Gerçek bellek kullanımı çalıştırıcıya, sürümüne,
  batch boyutuna, flash attention'a, GPU sürücüsüne ve başka nelerin çalıştığına
  bağlıdır. Ek yük terimi bir pratik kuraldır, belirli bir çalıştırıcının
  ölçümü değildir. "Sınırda"yı "çalışmayabilir" diye okuyun.
- **Hız ancak ölçülerek bilinir.** fitcheck, çalıştırmadığınız bir model için
  hız tahmini vermez. `fitcheck bench`, elinizdekini ölçer.
- **Katalog eskir.** Bir anlık görüntüdür (yukarıya bakın) ve yeni modelleri
  kaçırır. Parametre sayıları ve dikkat yapıları modellerin yayımlanmış
  yapılandırmalarından alındı; hata olabilir ve bir kullanıcı dosyasıyla
  düzeltilebilir.
- **Basitleştirilmiş dikkat hesabı.** Kayan pencereli dikkat (Gemma 2 ve 3,
  gpt-oss) tam dikkat gibi sayılır; bu modellerin KV tahminleri yüksek
  taraftadır. DeepSeek-R1 için sıkıştırılmış (latent) KV önbelleği
  varsayılır. Çok kipli modellerin görüntü kodlayıcıları hesaba katılmaz.
- **Nicemleme boyutları tipik değerlerdir.** K-quant karışımlarının ağırlık
  başına bit değeri modelden modele biraz değişir; gpt-oss dosyaları,
  bazı tensörler BF16 kaldığı için MXFP4 değerinden büyüktür.
- **Birden çok GPU toplanır.** Çalıştırıcılar bir modeli kartlara bölebilir,
  ama her kartta modellenmeyen bir miktar ek bellek gerekir.
- **Algılama boşlukları.** Linux'ta Intel harici GPU'lar ve bazı AMD APU'lar
  kullanılabilir bir video belleği boyutu bildirmez; tümleşik sayılırlar
  (`--vram` kullanın). Windows'ta NVIDIA dışındaki GPU'lar kayıt defterinden
  okunur ve bazı sürücülerde bu değer yanlış olabilir. Intel Mac'lerde GPU
  listelenir ama tahmin CPU'ya göre yapılır.
- **Ayrıştırıcıların yalnızca bir kısmı gerçek çıktıyla denendi.** Linux'taki
  `/proc/meminfo`, `/proc/cpuinfo` ve `lscpu` ayrıştırıcıları geliştirme
  makinesinde alınan çıktıyla denendi. nvidia-smi, lspci, macOS (`sysctl`,
  `vm_stat`, `system_profiler`) ve Windows (`reg.exe`) ayrıştırıcıları ise her
  aracın belgelenmiş biçiminde elle yazılmış örnek çıktılarla test ediliyor;
  bu makinelerden alınmış çıktılarla değil.
- **`bench` yalnızca yerel sahte (mock) sunucularla test edildi;** bunlar
  Ollama'nın ve OpenAI uyumlu akış API'lerinin davranışını taklit eder. Gerçek
  bir Ollama, llama.cpp ya da LM Studio ile denenmedi. Yalnızca düz HTTP
  konuşur (yerel çalıştırıcılar TLS kullanmaz), proxy ayarlarını yok sayar ve
  sunucu token sayısı bildirmezse akışla gelen parçaları token olarak sayar.
- Katalogdaki model notları `--lang tr` ile de İngilizcedir.

## Yol haritası

Fikirler, söz değil:

- Elinizdeki bir model dosyasını denetlemek için GGUF başlıklarını okumak.
- Ollama ya da LM Studio'da kurulu modelleri listeleyip tabloda işaretlemek.
- Token başına bayt değerini kaba bir hız üst sınırına çevirmek için bir
  bellek bant genişliği ölçümü.
- Kayan pencereyi hesaba katan KV tahminleri.
- Sizin seçtiğiniz bir adresten, sağlama toplamıyla, isteğe bağlı katalog
  güncellemesi.
- Intel Arc ve AMD APU'lar için daha iyi algılama.

## Katkıda bulunma

Hata bildirimleri ve pull request'ler İngilizce ya da Türkçe olarak memnuniyetle
karşılanır. Yanlış algılanan makinelerden alınmış `fitcheck hw --json` çıktısı
özellikle işe yarar. Bkz. [CONTRIBUTING.md](CONTRIBUTING.md).

## Lisans

[MIT](LICENSE) © The fitcheck contributors

---

<p align="center"><sub><a href="https://nexnexus.com">NEXNEXUS</a> bünyesinde geliştirilip sürdürülüyor.</sub></p>
