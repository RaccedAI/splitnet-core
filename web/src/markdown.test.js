import { test } from 'node:test'
import assert from 'node:assert/strict'
import { renderMarkdown } from './markdown.js'

test('renderMarkdown: formats, keeps model output inert, opens links in a new tab', () => {
  assert.equal(renderMarkdown('**hi**\nthere'), '<p><strong>hi</strong><br>\nthere</p>\n')
  assert.equal(renderMarkdown('<img src=x onerror=alert(1)>'), '<p>&lt;img src=x onerror=alert(1)&gt;</p>\n')
  assert.equal(renderMarkdown('[x](javascript:alert(1))'), '<p>[x](javascript:alert(1))</p>\n')
  assert.equal(renderMarkdown('![x](https://e.com/a.png)'), '<p>!<a href="https://e.com/a.png" target="_blank" rel="noopener noreferrer">x</a></p>\n')
  assert.equal(renderMarkdown('[x](https://e.com)'), '<p><a href="https://e.com" target="_blank" rel="noopener noreferrer">x</a></p>\n')
})
