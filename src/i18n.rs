//! English and Turkish texts. Each entry is written once with both
//! languages side by side; `{0}`, `{1}`, ... are placeholders.

use std::fmt::Display;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lang {
    En,
    Tr,
}

impl Lang {
    pub fn parse(s: &str) -> Option<Lang> {
        let s = s.trim().to_ascii_lowercase();
        if s.starts_with("tr") {
            Some(Lang::Tr)
        } else if s.starts_with("en") {
            Some(Lang::En)
        } else {
            None
        }
    }

    /// From `FITCHECK_LANG`, then the usual locale variables.
    pub fn from_env() -> Lang {
        if let Some(l) = std::env::var("FITCHECK_LANG")
            .ok()
            .and_then(|v| Lang::parse(&v))
        {
            return l;
        }
        for k in ["LC_ALL", "LC_MESSAGES", "LANG"] {
            if let Ok(v) = std::env::var(k) {
                if !v.is_empty() {
                    return if v.to_ascii_lowercase().starts_with("tr") {
                        Lang::Tr
                    } else {
                        Lang::En
                    };
                }
            }
        }
        Lang::En
    }

    pub fn texts(self) -> &'static Texts {
        match self {
            Lang::En => &EN,
            Lang::Tr => &TR,
        }
    }

    pub fn decimal_comma(self) -> bool {
        self == Lang::Tr
    }
}

/// Replaces `{0}`, `{1}`, ... in `template`.
pub fn fill(template: &str, args: &[&dyn Display]) -> String {
    let mut out = template.to_string();
    for (i, a) in args.iter().enumerate() {
        out = out.replace(&format!("{{{i}}}"), &a.to_string());
    }
    out
}

macro_rules! texts {
    ($($key:ident => $en:expr, $tr:expr;)*) => {
        pub struct Texts { $(pub $key: &'static str,)* }
        pub static EN: Texts = Texts { $($key: $en,)* };
        pub static TR: Texts = Texts { $($key: $tr,)* };

        /// Every text as (key, English, Turkish), for checks.
        pub fn all_texts() -> Vec<(&'static str, &'static str, &'static str)> {
            vec![$((stringify!($key), $en, $tr),)*]
        }
    };
}

texts! {
    error => "error", "hata";
    hint => "hint", "ipucu";

    // Machine summary.
    this_machine => "This machine", "Bu makine";
    system => "System", "Sistem";
    ram => "RAM", "RAM";
    cpu => "CPU", "CPU";
    gpu => "GPU", "GPU";
    simd => "SIMD", "SIMD";
    ram_total_avail => "{0} total, {1} available", "toplam {0}, kullanılabilir {1}";
    ram_total => "{0} total", "toplam {0}";
    given_with_ram => "{0} (given with --ram)", "{0} (--ram ile verildi)";
    container_limit_short => "limited to {0} in this container", "bu konteynerde {0} ile sınırlı";
    cores_threads => "{0} cores / {1} threads", "{0} çekirdek / {1} iş parçacığı";
    threads => "{0} threads", "{0} iş parçacığı";
    unknown => "unknown", "bilinmiyor";
    none_found => "none found", "bulunamadı";
    none_word => "none", "yok";
    gpu_unified => "unified memory, the GPU may use {0}", "birleşik bellek, GPU'nun kullanabileceği {0}";
    gpu_integrated => "integrated, not used for the estimate", "tümleşik, tahminde kullanılmıyor";
    gpu_not_used => "not used for the estimate", "tahminde kullanılmıyor";
    vram_unknown => "video memory unknown", "video belleği bilinmiyor";
    vram_in_use => "{0} in use", "{0} kullanımda";
    given_with_vram => "given with --vram", "--vram ile verildi";
    budget_gpu => "Usable for a model: {0} on the GPU and {1} of RAM. Context: {2} tokens.",
        "Bir modelin kullanabileceği: GPU'da {0}, RAM'de {1}. Bağlam: {2} token.";
    budget_cpu => "Usable for a model: {0} of RAM (no GPU in use). Context: {1} tokens.",
        "Bir modelin kullanabileceği: RAM'de {0} (GPU kullanılmıyor). Bağlam: {1} token.";
    budget_unified => "Usable for a model: {0} of unified memory, up to {1} of it on the GPU. Context: {2} tokens.",
        "Bir modelin kullanabileceği: {0} birleşik bellek, bunun en fazla {1} kadarı GPU'da. Bağlam: {2} token.";
    notes_title => "Not detected, or worth knowing", "Algılanamayanlar ve bilinmesi gerekenler";

    // Tables.
    col_model => "MODEL", "MODEL";
    col_id => "ID", "KİMLİK";
    col_params => "PARAMS", "PARAMETRE";
    col_quant => "QUANT", "NİCEMLEME";
    col_memory => "MEMORY", "BELLEK";
    col_runs => "RUNS ON", "ÇALIŞTIĞI YER";
    col_ollama => "OLLAMA", "OLLAMA";
    col_tags => "TAGS", "ETİKETLER";
    col_bits => "BITS", "BİT";
    col_quality => "QUALITY", "KALİTE";
    col_weights => "WEIGHTS", "AĞIRLIKLAR";
    col_kv => "KV", "KV";
    col_total => "TOTAL", "TOPLAM";
    active_suffix => "{0} active", "{0} etkin";

    v_gpu => "GPU", "GPU";
    v_partial => "partial, {0} on GPU", "kısmi, {0} GPU'da";
    v_cpu => "CPU only", "yalnız CPU";
    v_too_large => "too large", "çok büyük";
    tight => "tight", "sınırda";
    recommended => "recommended", "önerilen";

    q_low => "low", "düşük";
    q_ok => "ok", "orta";
    q_good => "good", "iyi";
    q_high => "high", "yüksek";
    q_near_lossless => "near-lossless", "kayıpsıza yakın";
    q_original => "original", "orijinal";

    // Default view.
    recommended_title => "Recommended for this machine", "Bu makine için öneriler";
    legend_gpu => "GPU       fits in video memory; the fastest way to run it.",
        "GPU       video belleğine sığar; en hızlı çalıştığı durum.";
    legend_partial => "partial   split between GPU and RAM; works, but slower than on the GPU alone.",
        "kısmi     GPU ile RAM arasında bölünür; çalışır ama yalnız GPU'dakinden yavaştır.";
    legend_cpu => "CPU only  runs from RAM; fine for small models, slow for large ones.",
        "yalnız CPU  RAM'den çalışır; küçük modellerde iş görür, büyüklerde yavaştır.";
    legend_tight => "tight     over 90% of the memory it relies on, or more than is free right now.",
        "sınırda   dayandığı belleğin %90'ından fazlası ya da şu an boş olandan fazlası.";
    legend_low => "Q2_K/Q3_K_M  low-quality quantization, shown only when nothing better fits.",
        "Q2_K/Q3_K_M  düşük kaliteli nicemleme; yalnızca daha iyisi sığmadığında gösterilir.";
    nothing_runs => "None of the {0} catalog models fit in this machine's memory at a context of {1} tokens.",
        "Katalogdaki {0} modelin hiçbiri {1} token bağlamla bu makinenin belleğine sığmıyor.";
    nothing_runs_hint => "Try a smaller context (--ctx 2048) or look at `fitcheck list` for the closest ones.",
        "Daha küçük bir bağlam deneyin (--ctx 2048) ya da en yakın olanlar için `fitcheck list` komutuna bakın.";
    footer_counts => "{0} of {1} catalog models run here, {2} are too large. Above: one per family and purpose.",
        "Katalogdaki {1} modelden {0} tanesi burada çalışır, {2} tanesi çok büyük. Yukarıda: aile ve amaç başına bir model.";
    footer_more => "`fitcheck list` shows all of them, `fitcheck why <model>` shows the arithmetic.",
        "Hepsini `fitcheck list`, hesabın ayrıntısını `fitcheck why <model>` gösterir.";
    footer_speed => "These are memory estimates, not speeds. Measure speed with `fitcheck bench --model <name>`.",
        "Bunlar bellek tahminidir, hız değil. Hızı `fitcheck bench --model <ad>` ile ölçün.";
    ram_unknown_error => "could not detect the amount of RAM; pass it with --ram <GiB>, for example --ram 16",
        "RAM miktarı algılanamadı; --ram <GiB> ile verin, örneğin --ram 16";

    // list
    list_count => "{0} of {1} models shown.", "{1} modelden {0} tanesi gösteriliyor.";
    list_empty => "No model matches these filters.", "Bu filtrelere uyan model yok.";
    at_quant => "Evaluated at {0} for every model.", "Her model {0} ile değerlendirildi.";

    // why
    w_params => "parameters", "parametre";
    w_active => "{0} used per token", "token başına {0} kullanılıyor";
    w_layers => "layers", "katman";
    w_kv_layout => "{0} KV heads × {1}", "{0} KV başlığı × {1}";
    w_kv_values => "{0} cached values per layer and token", "katman ve token başına {0} önbellek değeri";
    w_max_ctx => "context up to {0} tokens", "en fazla {0} token bağlam";
    w_license => "License", "Lisans";
    w_released => "released {0}", "yayın {0}";
    w_ollama => "Ollama", "Ollama";
    w_memory_at => "Memory at {0} ({1} bits per weight), context {2}, {3} KV cache",
        "{0} ile bellek (ağırlık başına {1} bit), {2} bağlam, {3} KV önbelleği";
    w_weights => "weights", "ağırlıklar";
    w_kv => "KV cache", "KV önbelleği";
    w_overhead => "overhead", "ek yük";
    w_total => "total", "toplam";
    w_kv_formula => "{0} layers × {1} values × {2} tokens × {3} bytes",
        "{0} katman × {1} değer × {2} token × {3} bayt";
    w_bytes => "bytes", "bayt";
    w_gpu_budget => "GPU budget", "GPU bütçesi";
    w_ram_budget => "RAM budget", "RAM bütçesi";
    w_reserve => "reserve", "pay";
    w_free_now => "{0} free now", "şu an {0} boş";
    w_none => "none", "yok";
    c_gpu => "→ Runs on the GPU: needs {0} of {1}.", "→ GPU'da çalışır: {1} içinden {0} gerekiyor.";
    c_partial => "→ Partial offload: about {0} of the weights on the GPU, {1} in RAM.",
        "→ Kısmi yükleme: ağırlıkların yaklaşık {0} kadarı GPU'da, {1} RAM'de.";
    c_cpu => "→ CPU only: needs {0} of the {1} RAM budget.", "→ Yalnız CPU: {1} RAM bütçesinden {0} gerekiyor.";
    c_too_large => "→ Too large: needs {0}; this machine can give at most {1}.",
        "→ Çok büyük: {0} gerekiyor; bu makine en fazla {1} verebilir.";
    c_tight_headroom => "  Tight: that is over 90% of the memory it relies on; other programs can push it over.",
        "  Sınırda: dayandığı belleğin %90'ından fazlası; başka programlar bunu aşmasına yol açabilir.";
    c_tight_avail => "  Tight: more than the {0} of RAM free right now; close other programs first.",
        "  Sınırda: şu an boş olan {0} RAM'den fazla; önce başka programları kapatın.";
    all_quants => "All quantizations", "Tüm nicemleme seviyeleri";
    w_bandwidth => "Each generated token reads about {0} of weights, so speed is capped at roughly memory bandwidth ÷ {0}. fitcheck does not know your bandwidth; `fitcheck bench` measures the real speed.",
        "Üretilen her token için yaklaşık {0} ağırlık okunur; hız kabaca bellek bant genişliği ÷ {0} ile sınırlıdır. fitcheck bant genişliğinizi bilmez; gerçek hızı `fitcheck bench` ölçer.";
    w_note => "Note", "Not";
    ctx_capped => "the model supports at most {0} tokens of context; using {0} instead of {1}",
        "model en fazla {0} token bağlamı destekliyor; {1} yerine {0} kullanılıyor";
    not_found => "no model \"{0}\" in the catalog", "katalogda \"{0}\" adlı model yok";
    did_you_mean => "did you mean: {0}?", "şunlardan biri mi: {0}?";
    see_list => "`fitcheck list` shows every model id", "tüm model kimliklerini `fitcheck list` gösterir";
    quant_unknown => "unknown quantization \"{0}\"; known: {1}", "bilinmeyen nicemleme \"{0}\"; bilinenler: {1}";
    quant_not_offered => "{0} is not offered as {1}; it is offered as {2}", "{0} için {1} yok; mevcut olanlar: {2}";

    // Notes.
    n_ram_unknown => "Could not read the amount of RAM. Pass it with --ram <GiB>.",
        "RAM miktarı okunamadı. --ram <GiB> ile verin.";
    n_avail_unknown => "Could not read how much RAM is free right now; \"tight\" only checks the total.",
        "Şu an ne kadar RAM boş olduğu okunamadı; \"sınırda\" uyarısı yalnızca toplamı dikkate alır.";
    n_container => "Running in a container limited to {0}; the estimate uses that limit.",
        "{0} ile sınırlı bir konteynerde çalışıyor; tahmin bu sınırı kullanır.";
    n_cpu_model => "Could not read the CPU model name.", "CPU model adı okunamadı.";
    n_phys_cores => "Physical core count unknown; only threads are shown.",
        "Fiziksel çekirdek sayısı bilinmiyor; yalnızca iş parçacıkları gösteriliyor.";
    n_nvidia_failed => "nvidia-smi is installed but did not work ({0}); NVIDIA GPUs may be missing. Pass --vram <GiB> if so.",
        "nvidia-smi kurulu ama çalışmadı ({0}); NVIDIA GPU'lar eksik olabilir. Öyleyse --vram <GiB> verin.";
    n_vram_unknown => "{0}: video memory could not be read. Pass --vram <GiB> to include it.",
        "{0}: video belleği okunamadı. Hesaba katmak için --vram <GiB> verin.";
    n_no_gpu => "No GPU found. The estimate assumes the CPU. If this machine has one, pass --vram <GiB>.",
        "GPU bulunamadı. Tahmin CPU'ya göre yapıldı. Bu makinede GPU varsa --vram <GiB> verin.";
    n_detect_limited => "GPU detection on {0} only asks nvidia-smi.", "{0} üzerinde GPU algılama yalnızca nvidia-smi'ye bakar.";
    n_integrated => "Only integrated graphics found ({0}). It shares system RAM, so the estimate assumes the CPU.",
        "Yalnızca tümleşik grafik bulundu ({0}). Sistem RAM'ini paylaştığı için tahmin CPU'ya göre yapıldı.";
    n_unsupported => "{0}: common local runtimes do not accelerate on this GPU under macOS; the estimate assumes the CPU.",
        "{0}: yaygın yerel çalıştırıcılar macOS'ta bu GPU'yu hızlandırma için kullanmaz; tahmin CPU'ya göre yapıldı.";
    n_apple_default => "macOS lets the GPU use about {0} of the unified memory. This is an approximation of the default; the iogpu.wired_limit_mb setting changes it.",
        "macOS, GPU'nun birleşik belleğin yaklaşık {0} kadarını kullanmasına izin verir. Bu varsayılanın yaklaşık değeridir; iogpu.wired_limit_mb ayarı bunu değiştirir.";
    n_apple_sysctl => "macOS lets the GPU use {0} (set with iogpu.wired_limit_mb).",
        "macOS, GPU'nun {0} kullanmasına izin veriyor (iogpu.wired_limit_mb ile ayarlanmış).";
    n_no_avx2 => "This CPU has no AVX2. CPU inference will be slow, and some prebuilt runtimes will not start.",
        "Bu CPU'da AVX2 yok. CPU ile çıkarım yavaş olur ve bazı hazır derlenmiş çalıştırıcılar açılmaz.";
    n_multi_gpu => "{0} GPUs: their memory is added up. Runtimes can split a model across GPUs, with some extra overhead on each.",
        "{0} GPU: bellekleri toplanarak hesaplandı. Çalıştırıcılar bir modeli GPU'lara bölebilir, her birinde biraz ek yük olur.";
    n_nothing => "Nothing missing.", "Eksik bir şey yok.";

    // bench
    b_connected => "Benchmarking {0} at {1} ({2})", "{0} ölçülüyor: {1} ({2})";
    b_warmup => "warm-up done", "ısınma tamam";
    b_warmup_load => "warm-up done, model load took {0}", "ısınma tamam, model {0} sürede yüklendi";
    b_run => "run {0}: {1}, first token after {2}, {3} tokens", "deneme {0}: {1}, ilk token {2} sonra, {3} token";
    b_result => "Result, median of {0} runs", "Sonuç, {0} denemenin ortancası";
    b_gen => "generation", "üretim";
    b_ttft => "time to first token", "ilk tokene kadar geçen süre";
    b_prompt => "prompt processing", "istem işleme";
    tok_s => "{0} tokens/s", "{0} token/sn";
    b_src_server => "Token counts and rates come from the server's own statistics.",
        "Token sayıları ve hızlar sunucunun kendi istatistiklerinden alındı.";
    b_src_stream => "Token counts come from the server; the rate was measured from the stream, between the first and the last token.",
        "Token sayıları sunucudan alındı; hız, akıştaki ilk ve son token arasında ölçüldü.";
    b_src_chunks => "The server reported no token counts; fitcheck counted streamed chunks, which are usually, but not always, one token each.",
        "Sunucu token sayısı bildirmedi; fitcheck akışla gelen parçaları saydı. Bunlar genellikle, ama her zaman değil, birer tokendir.";
    b_ttft_note => "Time to first token includes reading the {0}-character prompt.",
        "İlk tokene kadar geçen süre {0} karakterlik istemin işlenmesini de içerir.";
    b_no_server => "no local runtime answered at {0}", "{0} adreslerinde yanıt veren yerel çalıştırıcı yok";
    b_no_server_hint => "start Ollama, llama.cpp's server or LM Studio, or pass --url",
        "Ollama'yı, llama.cpp sunucusunu ya da LM Studio'yu başlatın veya --url verin";
    b_unreachable => "could not reach {0}: {1}", "{0} adresine ulaşılamadı: {1}";
    b_https => "https URLs are not supported; local runtimes listen on plain http",
        "https adresleri desteklenmiyor; yerel çalıştırıcılar düz http üzerinden dinler";
    b_pick => "the server has several models; choose one with --model", "sunucuda birden çok model var; --model ile birini seçin";
    b_available => "available: {0}", "mevcut: {0}";
    b_not_found => "model \"{0}\" is not on the server", "\"{0}\" modeli sunucuda yok";
    b_pull_hint => "with Ollama, download it first (ollama pull {0}); with other servers, load it first",
        "Ollama'da önce indirin (ollama pull {0}); diğer sunucularda önce yükleyin";
    b_no_models => "the server lists no models; download or load one first", "sunucu hiç model listelemiyor; önce bir model indirin veya yükleyin";
    b_http => "the server answered HTTP {0}: {1}", "sunucu HTTP {0} ile yanıt verdi: {1}";
    b_not_recognized => "{0} answered, but not like Ollama or an OpenAI-compatible server; choose with --api",
        "{0} yanıt verdi ama Ollama ya da OpenAI uyumlu bir sunucu gibi değil; --api ile seçin";
    b_protocol => "unexpected response from the server: {0}", "sunucudan beklenmeyen yanıt: {0}";
    b_no_tokens => "the server returned no text; is the model loaded and working?", "sunucu hiç metin döndürmedi; model yüklü ve çalışıyor mu?";

    // catalog
    cat_ok => "Catalog OK: {0} models, {1} quantization levels.", "Katalog geçerli: {0} model, {1} nicemleme seviyesi.";
    cat_exists => "{0} (exists, merged into the built-in catalog)", "{0} (mevcut, yerleşik katalogla birleştiriliyor)";
    cat_missing => "{0} (not created; fitcheck uses only the built-in catalog)", "{0} (oluşturulmamış; fitcheck yalnızca yerleşik kataloğu kullanır)";
    cat_no_path => "no user catalog location: neither HOME nor APPDATA is set", "kullanıcı kataloğu konumu yok: HOME da APPDATA da tanımlı değil";
}

#[cfg(test)]
mod tests {
    use super::*;

    fn placeholders(s: &str) -> Vec<usize> {
        let mut v: Vec<usize> = (0..10)
            .filter(|i| s.contains(&format!("{{{i}}}")))
            .collect();
        v.dedup();
        v
    }

    #[test]
    fn both_languages_use_the_same_placeholders() {
        for (key, en, tr) in all_texts() {
            assert_eq!(placeholders(en), placeholders(tr), "{key}");
            assert!(!tr.is_empty() && !en.is_empty(), "{key}");
        }
    }

    #[test]
    fn fill_and_parse() {
        assert_eq!(fill("{0} of {1}, {0}", &[&1, &"x"]), "1 of x, 1");
        assert_eq!(Lang::parse("tr_TR.UTF-8"), Some(Lang::Tr));
        assert_eq!(Lang::parse("EN"), Some(Lang::En));
        assert_eq!(Lang::parse("de"), None);
    }
}
