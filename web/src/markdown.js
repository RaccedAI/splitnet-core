// Assistant markdown → HTML. markdown-it is safe by default: raw HTML is escaped, javascript:/data: links are dropped.
import MarkdownIt from 'markdown-it'

const md = new MarkdownIt({ breaks: true, linkify: true }) // breaks: models use single newlines as line breaks
md.disable('image') // never fetch model-chosen URLs; ![x](u) degrades to a plain link
// New tab: following a link in place would unload the page and lose the in-memory chat. No opener, no referrer: the
// target is model-chosen.
md.renderer.rules.link_open = (tokens, i, opts, env, self) => {
  tokens[i].attrSet('target', '_blank')
  tokens[i].attrSet('rel', 'noopener noreferrer')
  return self.renderToken(tokens, i, opts)
}

/** renderMarkdown renders assistant markdown to inert HTML. */
export const renderMarkdown = text => md.render(text)
