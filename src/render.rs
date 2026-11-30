//! Terminal output: numbers, colors and tables.

use crate::estimate::{Estimate, Tight, Verdict};
use crate::i18n::{fill, Lang, Texts};
use std::io::IsTerminal;

#[derive(Debug, Clone, Copy)]
pub struct Style {
    pub color: bool,
    pub lang: Lang,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Color {
    Plain,
    Bold,
    Dim,
    Accent,
    Green,
    Yellow,
    Cyan,
    Red,
}

impl Style {
    /// Colors only on a terminal, and never when `NO_COLOR` is set.
    pub fn detect(no_color_flag: bool, lang: Lang) -> Style {
        let no_color_env = std::env::var_os("NO_COLOR").is_some_and(|v| !v.is_empty());
        Style {
            color: !no_color_flag && !no_color_env && std::io::stdout().is_terminal(),
            lang,
        }
    }

    pub fn t(&self) -> &'static Texts {
        self.lang.texts()
    }

    pub fn paint(&self, text: &str, c: Color) -> String {
        if !self.color || c == Color::Plain || text.is_empty() {
            return text.to_string();
        }
        let code = match c {
            Color::Plain => "",
            Color::Bold => "1",
            Color::Dim => "2",
            Color::Accent => "1;38;5;208",
            Color::Green => "32",
            Color::Yellow => "33",
            Color::Cyan => "36",
            Color::Red => "31",
        };
        format!("\x1b[{code}m{text}\x1b[0m")
    }

    /// A number with `decimals` places and the language's decimal mark.
    pub fn num(&self, v: f64, decimals: usize) -> String {
        let s = format!("{v:.decimals$}");
        if self.lang.decimal_comma() {
            s.replace('.', ",")
        } else {
            s
        }
    }

    /// Bytes as GiB: two decimals below 10 GiB, one above.
    pub fn gib(&self, bytes: u64) -> String {
        let g = bytes as f64 / (1u64 << 30) as f64;
        let d = if g < 10.0 { 2 } else { 1 };
        format!("{} GiB", self.num(g, d))
    }

    pub fn percent(&self, share: f64) -> String {
        let p = (share * 100.0).round() as i64;
        match self.lang {
            Lang::Tr => format!("%{p}"),
            Lang::En => format!("{p}%"),
        }
    }

    /// Parameter count: "8.03B", "0.49B", "405.9B".
    pub fn params(&self, b: f64) -> String {
        let d = if b < 10.0 { 2 } else { 1 };
        format!("{}B", self.num(b, d))
    }

    pub fn duration_ms(&self, ms: f64) -> String {
        if ms < 1000.0 {
            format!("{} ms", self.num(ms, 0))
        } else {
            let unit = match self.lang {
                Lang::En => "s",
                Lang::Tr => "sn",
            };
            format!("{} {unit}", self.num(ms / 1000.0, 2))
        }
    }

    pub fn verdict(&self, v: Verdict, gpu_share: f64) -> (String, Color) {
        let t = self.t();
        match v {
            Verdict::Gpu => (t.v_gpu.to_string(), Color::Green),
            Verdict::Partial => (
                fill(t.v_partial, &[&self.percent(gpu_share)]),
                Color::Yellow,
            ),
            Verdict::Cpu => (t.v_cpu.to_string(), Color::Cyan),
            Verdict::TooLarge => (t.v_too_large.to_string(), Color::Red),
        }
    }

    /// Verdict text for an estimate, with the "tight" marker.
    pub fn estimate_verdict(&self, e: &Estimate) -> (String, Color) {
        let (mut s, c) = self.verdict(e.verdict, e.gpu_share);
        if e.tight.is_some() {
            s = format!("{s} ({})", self.t().tight);
        }
        (s, c)
    }

    pub fn quality(&self, q: &str) -> String {
        let t = self.t();
        match q {
            "low" => t.q_low,
            "ok" => t.q_ok,
            "good" => t.q_good,
            "high" => t.q_high,
            "near-lossless" => t.q_near_lossless,
            "original" => t.q_original,
            other => other,
        }
        .to_string()
    }

    pub fn tight_text(&self, tight: Tight, available: Option<u64>) -> String {
        match tight {
            Tight::LittleHeadroom => self.t().c_tight_headroom.to_string(),
            Tight::ExceedsAvailable => {
                fill(self.t().c_tight_avail, &[&self.gib(available.unwrap_or(0))])
            }
        }
    }
}

/// Word-wraps `text` to `width` columns; continuation lines start with `indent`.
pub fn wrap(text: &str, width: usize, indent: &str) -> String {
    let mut out = String::new();
    let mut col = 0;
    for word in text.split_whitespace() {
        let w = word.chars().count();
        if col > 0 && col + 1 + w > width {
            out.push('\n');
            out.push_str(indent);
            col = indent.chars().count();
        } else if col > 0 {
            out.push(' ');
            col += 1;
        }
        out.push_str(word);
        col += w;
    }
    out
}

/// A simple left-aligned table. Numeric columns can be right-aligned.
pub struct Table {
    headers: Vec<String>,
    right: Vec<bool>,
    rows: Vec<Vec<(String, Color)>>,
}

impl Table {
    pub fn new(headers: &[&str]) -> Table {
        Table {
            headers: headers.iter().map(|s| s.to_string()).collect(),
            right: vec![false; headers.len()],
            rows: Vec::new(),
        }
    }

    pub fn align_right(mut self, col: usize) -> Table {
        self.right[col] = true;
        self
    }

    pub fn row(&mut self, cells: Vec<(String, Color)>) {
        self.rows.push(cells);
    }

    pub fn render(&self, st: &Style) -> String {
        let n = self.headers.len();
        let width = |s: &str| s.chars().count();
        let mut w: Vec<usize> = self.headers.iter().map(|h| width(h)).collect();
        for r in &self.rows {
            for (i, (c, _)) in r.iter().enumerate().take(n) {
                w[i] = w[i].max(width(c));
            }
        }
        // Drop columns that are empty in every row (e.g. OLLAMA for a custom catalog).
        let keep: Vec<bool> = (0..n)
            .map(|i| {
                self.rows.is_empty()
                    || self
                        .rows
                        .iter()
                        .any(|r| r.get(i).is_some_and(|c| !c.0.is_empty()))
            })
            .collect();
        let mut out = String::new();
        let line = |cells: Vec<(String, Color)>, out: &mut String| {
            let mut parts = Vec::new();
            let last = (0..n).rev().find(|i| keep[*i]).unwrap_or(0);
            for (i, (text, color)) in cells.into_iter().enumerate().take(n) {
                if !keep[i] {
                    continue;
                }
                let pad = w[i] - width(&text);
                let painted = st.paint(&text, color);
                let cell = if self.right[i] {
                    format!("{}{painted}", " ".repeat(pad))
                } else if i == last {
                    painted
                } else {
                    format!("{painted}{}", " ".repeat(pad))
                };
                parts.push(cell);
            }
            out.push_str(parts.join("  ").trim_end());
            out.push('\n');
        };
        line(
            self.headers
                .iter()
                .map(|h| (h.clone(), Color::Bold))
                .collect(),
            &mut out,
        );
        for r in &self.rows {
            line(r.clone(), &mut out);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st(lang: Lang) -> Style {
        Style { color: false, lang }
    }

    #[test]
    fn numbers_follow_the_language() {
        assert_eq!(st(Lang::En).gib(5 << 29), "2.50 GiB");
        assert_eq!(st(Lang::Tr).gib(5 << 29), "2,50 GiB");
        assert_eq!(st(Lang::En).gib(12 << 30), "12.0 GiB");
        assert_eq!(st(Lang::Tr).percent(0.724), "%72");
        assert_eq!(st(Lang::En).percent(0.724), "72%");
        assert_eq!(st(Lang::En).params(8.03), "8.03B");
        assert_eq!(st(Lang::En).params(405.9), "405.9B");
        assert_eq!(st(Lang::En).duration_ms(312.4), "312 ms");
        assert_eq!(st(Lang::Tr).duration_ms(2310.0), "2,31 sn");
    }

    #[test]
    fn wrapping() {
        assert_eq!(wrap("aa bb cc dd", 5, "  "), "aa bb\n  cc\n  dd");
        assert_eq!(wrap("short", 80, ""), "short");
    }

    #[test]
    fn table_aligns_and_drops_empty_columns() {
        let mut t = Table::new(&["A", "B", "C"]).align_right(2);
        t.row(vec![
            ("x".into(), Color::Plain),
            (String::new(), Color::Plain),
            ("1".into(), Color::Plain),
        ]);
        t.row(vec![
            ("long".into(), Color::Plain),
            (String::new(), Color::Plain),
            ("100".into(), Color::Plain),
        ]);
        let s = t.render(&st(Lang::En));
        assert_eq!(s, "A       C\nx       1\nlong  100\n");
    }
}
