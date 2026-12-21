// Lightweight, zero-dependency, XSS-safe Markdown + code syntax highlighter for AI-Rig Chat.

export function escapeHtml(str) {
  return String(str)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}

function sanitizeUrl(raw) {
  const trimmed = String(raw || '').trim();
  if (/^(https?:|mailto:|\/)/i.test(trimmed)) {
    return escapeHtml(trimmed);
  }
  return '';
}

const LANG_KEYWORDS = {
  rust: /\b(fn|let|mut|pub|struct|enum|impl|trait|for|in|while|loop|match|if|else|return|use|mod|crate|super|self|Self|where|async|await|move|ref|const|static|type|unsafe|extern|as|break|continue|true|false|Some|None|Ok|Err|Result|Option|Vec|String|Arc|Box)\b/g,
  python: /\b(def|class|return|import|from|as|if|elif|else|for|while|in|try|except|finally|with|yield|lambda|pass|break|continue|async|await|True|False|None|and|or|not|is|global|nonlocal|raise|assert)\b/g,
  js: /\b(function|const|let|var|return|if|else|for|while|do|switch|case|break|continue|class|extends|new|this|super|import|export|from|default|async|await|try|catch|finally|throw|typeof|instanceof|in|of|true|false|null|undefined|interface|type|enum|implements|private|public|readonly)\b/g,
  c: /\b(void|int|char|float|double|long|short|unsigned|signed|struct|union|enum|typedef|const|static|extern|inline|return|if|else|for|while|do|switch|case|break|continue|sizeof|nullptr|true|false|class|namespace|template|typename|auto|__global__|__device__|__shared__|__host__)\b/g,
  bash: /\b(if|then|else|elif|fi|for|do|done|while|case|esac|in|function|return|export|local|echo|printf|exit|set|unset|cd|ls|grep|awk|sed|curl|cargo|git|sudo|systemctl)\b/g,
  sql: /\b(SELECT|FROM|WHERE|JOIN|LEFT|RIGHT|INNER|OUTER|ON|GROUP|BY|ORDER|LIMIT|INSERT|INTO|VALUES|UPDATE|SET|DELETE|CREATE|TABLE|ALTER|DROP|AS|AND|OR|NOT|NULL|PRIMARY|KEY|INDEX|DISTINCT|COUNT|SUM|AVG)\b/gi,
};

function resolveLangKey(lang) {
  const l = String(lang || '').trim().toLowerCase();
  if (['rs', 'rust'].includes(l)) return 'rust';
  if (['py', 'python'].includes(l)) return 'python';
  if (['js', 'jsx', 'ts', 'tsx', 'mjs', 'cjs', 'javascript', 'typescript'].includes(l)) return 'js';
  if (['c', 'h', 'cpp', 'cc', 'cxx', 'hpp', 'hip', 'cuda', 'cu', 'go', 'java'].includes(l)) return 'c';
  if (['sh', 'bash', 'zsh', 'shell'].includes(l)) return 'bash';
  if (['sql', 'sqlite', 'postgres'].includes(l)) return 'sql';
  if (['json', 'jsonc'].includes(l)) return 'json';
  return '';
}

function highlightCode(code, lang) {
  const key = resolveLangKey(lang);
  const escaped = escapeHtml(code);
  if (!key) return escaped;

  if (key === 'json') {
    return escaped.replace(
      /(&quot;(?:\\.|[^&]|&(?!quot;))*?&quot;)\s*(:)?|\b(true|false|null)\b|\b(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b/g,
      (m, str, colon, bool, num) => {
        if (str && colon) return `<span class="tok-key">${str}</span>:`;
        if (str) return `<span class="tok-str">${str}</span>`;
        if (bool) return `<span class="tok-kw">${bool}</span>`;
        if (num) return `<span class="tok-num">${num}</span>`;
        return m;
      }
    );
  }

  // Tokenize comments and strings first so keywords inside them stay untouched.
  const tokens = [];
  const stash = (cls, text) => {
    const id = `\x00TOK${tokens.length}\x00`;
    tokens.push(`<span class="${cls}">${text}</span>`);
    return id;
  };

  let s = escaped;
  if (key === 'python' || key === 'bash') {
    s = s.replace(/(#[^\n]*)/g, (m) => stash('tok-com', m));
  } else {
    s = s.replace(/(\/\/[^\n]*|\/\*[\s\S]*?\*\/)/g, (m) => stash('tok-com', m));
  }
  s = s.replace(/(&quot;(?:\\.|[^&\n]|&(?!quot;))*?&quot;|&#39;(?:\\.|[^&\n]|&(?!#39;))*?&#39;|`[^`\n]*`)/g, (m) =>
    stash('tok-str', m)
  );

  const kwRe = LANG_KEYWORDS[key];
  if (kwRe) {
    s = s.replace(kwRe, '<span class="tok-kw">$&</span>');
  }
  s = s.replace(/\b(0x[0-9a-fA-F_]+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\b/g, '<span class="tok-num">$1</span>');
  return s.replace(/\x00TOK(\d+)\x00/g, (_, idx) => tokens[Number(idx)] || '');
}

function renderInline(raw) {
  const codeSpans = [];
  let s = escapeHtml(raw).replace(/`([^`\n]+)`/g, (_, inner) => {
    const id = `\x00CODE${codeSpans.length}\x00`;
    codeSpans.push(`<code class="inline-code">${inner}</code>`);
    return id;
  });

  // Links [label](url)
  s = s.replace(/\[([^\]]+)\]\(([^)\s]+)\)/g, (_, label, url) => {
    const safe = sanitizeUrl(url.replace(/&amp;/g, '&'));
    if (!safe) return label;
    return `<a href="${safe}" target="_blank" rel="noopener noreferrer">${label}</a>`;
  });

  // Bold + italic, bold, italic, strikethrough
  s = s.replace(/\*\*\*([^*]+)\*\*\*/g, '<strong><em>$1</em></strong>');
  s = s.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
  s = s.replace(/__([^_]+)__/g, '<strong>$1</strong>');
  s = s.replace(/(^|[\s(])\*([^*\n]+)\*(?=[\s).,!?:;]|$)/g, '$1<em>$2</em>');
  s = s.replace(/~~([^~]+)~~/g, '<del>$1</del>');

  return s.replace(/\x00CODE(\d+)\x00/g, (_, idx) => codeSpans[Number(idx)] || '');
}

function isTableSeparator(line) {
  return /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)+\|?\s*$/.test(line);
}

function splitTableRow(line) {
  return line
    .trim()
    .replace(/^\|/, '')
    .replace(/\|$/, '')
    .split('|')
    .map((cell) => cell.trim());
}

export function renderMarkdown(source) {
  const text = String(source || '').replace(/\r\n?/g, '\n');
  if (!text.trim()) return '';

  // Extract fenced code blocks first (also handles unclosed streaming fences gracefully).
  const fences = [];
  const withPlaceholders = text.replace(
    /```([a-zA-Z0-9_+-]*)[ \t]*\n([\s\S]*?)(?:\n```(?=[ \t]*(?:\n|$))|$)/g,
    (_, lang, code) => {
      const idx = fences.length;
      const cleanLang = (lang || '').trim();
      const label = cleanLang || 'code';
      const highlighted = highlightCode(code.replace(/\n$/, ''), cleanLang);
      const rawEncoded = encodeURIComponent(code.replace(/\n$/, ''));
      fences.push(
        `<div class="code-block">` +
          `<div class="code-hdr">` +
            `<span class="code-lang">${escapeHtml(label)}</span>` +
            `<button type="button" class="code-copy-btn" data-copy-code="${rawEncoded}" title="Copy code">` +
              `<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>` +
              `<span>Copy</span>` +
            `</button>` +
          `</div>` +
          `<pre><code>${highlighted}</code></pre>` +
        `</div>`
      );
      return `\n\x00FENCE${idx}\x00\n`;
    }
  );

  const lines = withPlaceholders.split('\n');
  const html = [];
  let i = 0;

  while (i < lines.length) {
    const line = lines[i];
    const trimmed = line.trim();

    if (!trimmed) {
      i += 1;
      continue;
    }

    const fenceMatch = trimmed.match(/^\x00FENCE(\d+)\x00$/);
    if (fenceMatch) {
      html.push(fences[Number(fenceMatch[1])] || '');
      i += 1;
      continue;
    }

    // Horizontal rule
    if (/^(-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      html.push('<hr/>');
      i += 1;
      continue;
    }

    // Headings
    const heading = line.match(/^(#{1,6})\s+(.+)$/);
    if (heading) {
      const level = heading[1].length;
      html.push(`<h${level}>${renderInline(heading[2].trim())}</h${level}>`);
      i += 1;
      continue;
    }

    // Blockquote
    if (/^\s*>\s?/.test(line)) {
      const quoteLines = [];
      while (i < lines.length && /^\s*>\s?/.test(lines[i])) {
        quoteLines.push(lines[i].replace(/^\s*>\s?/, ''));
        i += 1;
      }
      html.push(`<blockquote>${renderMarkdown(quoteLines.join('\n'))}</blockquote>`);
      continue;
    }

    // Markdown table
    if (line.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
      const headers = splitTableRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes('|') && lines[i].trim() !== '') {
        rows.push(splitTableRow(lines[i]));
        i += 1;
      }
      const thead = `<thead><tr>${headers.map((h) => `<th>${renderInline(h)}</th>`).join('')}</tr></thead>`;
      const tbody = `<tbody>${rows
        .map((r) => `<tr>${headers.map((_, ci) => `<td>${renderInline(r[ci] || '')}</td>`).join('')}</tr>`)
        .join('')}</tbody>`;
      html.push(`<div class="md-table-wrap"><table>${thead}${tbody}</table></div>`);
      continue;
    }

    // Unordered list
    if (/^\s*[-*+]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*+]\s+/.test(lines[i])) {
        const itemText = lines[i].replace(/^\s*[-*+]\s+/, '');
        const task = itemText.match(/^\[( |x|X)\]\s+(.*)$/);
        if (task) {
          const checked = task[1].toLowerCase() === 'x' ? 'checked' : '';
          items.push(
            `<li class="task-item"><input type="checkbox" disabled ${checked}/> <span>${renderInline(task[2])}</span></li>`
          );
        } else {
          items.push(`<li>${renderInline(itemText)}</li>`);
        }
        i += 1;
      }
      html.push(`<ul>${items.join('')}</ul>`);
      continue;
    }

    // Ordered list
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${renderInline(lines[i].replace(/^\s*\d+\.\s+/, ''))}</li>`);
        i += 1;
      }
      html.push(`<ol>${items.join('')}</ol>`);
      continue;
    }

    // Paragraph (stop before block-level constructs)
    const para = [];
    while (
      i < lines.length &&
      lines[i].trim() !== '' &&
      !/^\x00FENCE\d+\x00$/.test(lines[i].trim()) &&
      !/^(#{1,6})\s+/.test(lines[i]) &&
      !/^\s*>\s?/.test(lines[i]) &&
      !/^\s*[-*+]\s+/.test(lines[i]) &&
      !/^\s*\d+\.\s+/.test(lines[i]) &&
      !/^(-{3,}|\*{3,}|_{3,})$/.test(lines[i].trim()) &&
      !(lines[i].includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1]))
    ) {
      para.push(renderInline(lines[i]));
      i += 1;
    }
    if (para.length) {
      html.push(`<p>${para.join('<br/>')}</p>`);
    }
  }

  return html.join('\n');
}
