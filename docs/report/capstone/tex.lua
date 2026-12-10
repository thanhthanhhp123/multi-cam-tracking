-- LaTeX-only tweaks: centered cover block, new page before each level-1 heading
function Div(el)
  if el.attributes['custom-style'] == 'Center' then
    return {pandoc.RawBlock('latex', '\\begin{center}'), el, pandoc.RawBlock('latex', '\\end{center}')}
  end
end
function Header(el)
  if el.level == 1 then
    return {pandoc.RawBlock('latex', '\\newpage'), el}
  end
end
-- tables: LaTeX numbers captions itself, so drop the typed "Table N." and shrink the font
function Table(el)
  local c = el.caption.long
  if c[1] and c[1].content then
    local s = pandoc.utils.stringify(c[1])
    local rest = s:gsub('^Table [A-Z]?%d+%.%s*', '')
    c[1].content = pandoc.Inlines{pandoc.Str(rest)}
  end
  return el
end
-- figures: drop the typed "Figure N." (LaTeX numbers them itself)
function Figure(el)
  local c = el.caption.long
  if c[1] and c[1].content then
    local s = pandoc.utils.stringify(c[1])
    local rest = s:gsub('^Figure %d+%.%s*', '')
    c[1].content = pandoc.Inlines{pandoc.Str(rest)}
  end
  return el
end
