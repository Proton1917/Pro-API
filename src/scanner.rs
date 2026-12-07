use serde::{Deserialize, Serialize};

pub const MAX_ROUTES: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RouteId(pub usize);

impl RouteId {
    /// Human-readable route label: A..D when total_routes <= 4 for familiar compact labels, else R1..RN (and accepts both on parse!).
    pub fn label(self, total_routes: usize) -> String {
        if total_routes <= 4 {
            match self.0 {
                0 => "A".to_owned(),
                1 => "B".to_owned(),
                2 => "C".to_owned(),
                3 => "D".to_owned(),
                n => format!("R{}", n + 1),
            }
        } else {
            format!("R{}", self.0 + 1)
        }
    }

    pub fn parse(raw: &str, total_routes: usize) -> Option<Self> {
        let up = raw.trim().to_ascii_uppercase();
        let stripped = up
            .strip_prefix("ROUTE ")
            .or_else(|| up.strip_prefix("ROUTE"))
            .or_else(|| up.strip_prefix("路线 "))
            .or_else(|| up.strip_prefix("路线"))
            .unwrap_or(&up)
            .trim();

        let idx = if let Some(r_num) = stripped.strip_prefix('R')
            && let Ok(one_based) = r_num.parse::<usize>()
            && one_based >= 1
        {
            one_based - 1
        } else if stripped.len() == 1 {
            let b = stripped.as_bytes()[0];
            if b.is_ascii_uppercase() {
                (b - b'A') as usize
            } else if b.is_ascii_digit() {
                (b - b'0') as usize
            } else {
                return None;
            }
        } else if let Ok(zero_or_one) = stripped.parse::<usize>() {
            zero_or_one
        } else {
            return None;
        };

        (idx < total_routes).then_some(RouteId(idx))
    }

    pub fn parse_targets(raw: &str, sender: RouteId, total_routes: usize) -> Vec<RouteId> {
        let trimmed = raw.trim();
        if trimmed.eq_ignore_ascii_case("all") || trimmed == "*" {
            return (0..total_routes)
                .map(RouteId)
                .filter(|&r| r != sender)
                .collect();
        }
        let mut out = Vec::new();
        for part in trimmed.split([',', ';', '/', '|', ' ']) {
            if part.is_empty() {
                continue;
            }
            if let Some(idx) = Self::parse(part, total_routes)
                && idx != sender
                && !out.contains(&idx)
            {
                out.push(idx);
            }
        }
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MessageKind {
    Counterexample,
    Question,
    Evidence,
    SystemNotice,
}

impl MessageKind {
    pub fn parse(raw: Option<&str>, body: &str) -> Self {
        if let Some(kind) = raw {
            match kind.trim().to_ascii_lowercase().as_str() {
                "counterexample" | "refute" | "contradiction" | "blocker" => {
                    return MessageKind::Counterexample;
                }
                "question" | "ask" | "query" => return MessageKind::Question,
                "evidence" | "lemma" | "verify" | "reply" => return MessageKind::Evidence,
                _ => {}
            }
        }
        let lower = body.to_ascii_lowercase();
        if body.contains("反例")
            || body.contains("不成立")
            || lower.contains("counterexample")
            || lower.contains("fails for")
        {
            MessageKind::Counterexample
        } else if body.contains('？') || body.contains('?') {
            MessageKind::Question
        } else {
            MessageKind::Evidence
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            MessageKind::Counterexample => "counterexample",
            MessageKind::Question => "question",
            MessageKind::Evidence => "evidence",
            MessageKind::SystemNotice => "notice",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InlineSignal {
    Status {
        text: String,
    },
    Send {
        targets: Vec<RouteId>,
        kind: MessageKind,
        body: String,
    },
}

const MAX_TAG_HEADER_BYTES: usize = 512;
const MAX_TAG_BODY_BYTES: usize = 1536;

#[derive(Default)]
pub struct InlineTagScanner {
    tail: String,
}

#[derive(Default)]
pub struct ScannedReasoning {
    pub prose: String,
    pub signals: Vec<InlineSignal>,
}

impl InlineTagScanner {
    pub fn finish_step(&mut self) -> String {
        std::mem::take(&mut self.tail)
    }

    pub fn push(&mut self, sender: RouteId, total_routes: usize, delta: &str) -> ScannedReasoning {
        self.tail.push_str(delta);
        let mut scanned = ScannedReasoning::default();

        loop {
            let Some(open_pos) = find_next_supported_open(&self.tail) else {
                let consumed = self
                    .tail
                    .rfind('<')
                    .filter(|&idx| is_possible_tag_prefix(&self.tail[idx..]))
                    .unwrap_or(self.tail.len());
                scanned.prose.extend(self.tail.drain(..consumed));
                break;
            };
            scanned.prose.extend(self.tail.drain(..open_pos));

            let Some(gt_rel) = self.tail.find('>') else {
                if self.tail.len() > MAX_TAG_HEADER_BYTES {
                    scanned.prose.extend(self.tail.drain(..1));
                    continue;
                }
                break;
            };

            let header = self.tail[1..gt_rel].trim().to_owned();
            let is_status = header.eq_ignore_ascii_case("status")
                || header
                    .get(..6)
                    .is_some_and(|p| p.eq_ignore_ascii_case("status"))
                    && header[6..].starts_with(char::is_whitespace);
            let close_tag = if is_status { "</status>" } else { "</send>" };

            let body_start = gt_rel + 1;
            let nested_open_rel = find_next_supported_open(&self.tail[body_start..]);
            let close_rel = find_ascii_case_insensitive(&self.tail[body_start..], close_tag);

            if let Some(nested_rel) = nested_open_rel
                && close_rel.is_none_or(|c_rel| nested_rel < c_rel)
            {
                let flush_end = body_start + nested_rel;
                scanned.prose.extend(self.tail.drain(..flush_end));
                continue;
            }

            let Some(close_rel) = close_rel else {
                if self.tail.len().saturating_sub(body_start) > MAX_TAG_BODY_BYTES {
                    scanned.prose.extend(self.tail.drain(..body_start));
                    continue;
                }
                break;
            };

            let raw_body = self.tail[body_start..body_start + close_rel]
                .trim()
                .to_owned();
            let drain_end = body_start + close_rel + close_tag.len();
            self.tail.drain(..drain_end);

            if raw_body.is_empty() {
                continue;
            }

            if is_status {
                scanned
                    .signals
                    .push(InlineSignal::Status { text: raw_body });
            } else {
                let to_attr = extract_attr(&header, "to").unwrap_or_else(|| "all".to_owned());
                let kind_attr = extract_attr(&header, "kind");
                let targets = RouteId::parse_targets(&to_attr, sender, total_routes);
                if !targets.is_empty() {
                    let kind = MessageKind::parse(kind_attr.as_deref(), &raw_body);
                    scanned.signals.push(InlineSignal::Send {
                        targets,
                        kind,
                        body: raw_body,
                    });
                }
            }
        }

        scanned
    }
}

fn find_next_supported_open(haystack: &str) -> Option<usize> {
    let bytes = haystack.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let rest = &haystack[i..];
            if starts_with_tag_name(rest, "<status") || starts_with_tag_name(rest, "<send") {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn starts_with_tag_name(text: &str, prefix: &str) -> bool {
    if !text
        .get(..prefix.len())
        .is_some_and(|name| name.eq_ignore_ascii_case(prefix))
    {
        return false;
    }
    match text.as_bytes().get(prefix.len()) {
        None => false,
        Some(&b'>') => true,
        Some(&b) => b.is_ascii_whitespace(),
    }
}

fn is_possible_tag_prefix(fragment: &str) -> bool {
    if fragment.len() > "<status".len() {
        return false;
    }
    let lower = fragment.to_ascii_lowercase();
    "<status".starts_with(&lower) || "<send".starts_with(&lower)
}

fn find_ascii_case_insensitive(haystack: &str, needle_lower: &str) -> Option<usize> {
    let nlen = needle_lower.len();
    if haystack.len() < nlen {
        return None;
    }
    let hbytes = haystack.as_bytes();
    let nbytes = needle_lower.as_bytes();
    for i in 0..=(hbytes.len() - nlen) {
        if hbytes[i..i + nlen]
            .iter()
            .zip(nbytes.iter())
            .all(|(a, b)| a.to_ascii_lowercase() == *b)
        {
            return Some(i);
        }
    }
    None
}

fn extract_attr(header: &str, name: &str) -> Option<String> {
    let lower = header.to_ascii_lowercase();
    let pattern = format!("{name}=");
    let mut search_start = 0;
    let pos = loop {
        let rel = lower[search_start..].find(&pattern)?;
        let idx = search_start + rel;
        if idx == 0 || lower.as_bytes()[idx - 1].is_ascii_whitespace() {
            break idx;
        }
        search_start = idx + 1;
    };
    let rest = header[pos + pattern.len()..].trim_start();
    if let Some(stripped) = rest.strip_prefix('"') {
        let end = stripped.find('"')?;
        Some(stripped[..end].to_owned())
    } else if let Some(stripped) = rest.strip_prefix('\'') {
        let end = stripped.find('\'')?;
        Some(stripped[..end].to_owned())
    } else {
        let end = rest
            .find(|c: char| c.is_ascii_whitespace() || c == '>')
            .unwrap_or(rest.len());
        Some(rest[..end].to_owned())
    }
}
