const md = require('markdown-it');
const mermaid = require('markdown-it-mermaid').default;
module.exports = (opts) => md({ ...opts, html: true }).use(mermaid);
