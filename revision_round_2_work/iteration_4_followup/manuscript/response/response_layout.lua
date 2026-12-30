-- Keep short evidence tables intact and figures with their response.
-- Reviewer quotations and all numerical values remain in the Markdown source.
local first_section = true

function Header(el)
  if el.level == 1 then
    if first_section then
      first_section = false
      return el
    end
    return {pandoc.RawBlock('latex', '\\clearpage'), el}
  elseif el.level == 2 then
    return {pandoc.RawBlock('latex', '\\Needspace{8\\baselineskip}'), el}
  end
end

function Image(el)
  el.attributes.width = '100%'
  el.attributes.height = '50%'
  return el
end

function Blocks(blocks)
  local result = pandoc.List()
  local grouping_changes = false
  for _, block in ipairs(blocks) do
    local text = (block.t == 'Para') and pandoc.utils.stringify(block) or ''
    if text:match('^For the planar prediction') then
      result:insert(pandoc.RawBlock('latex', '\\Needspace{10\\baselineskip}'))
    end
    if text:match('^Change in manuscript%.') then
      result:insert(pandoc.RawBlock('latex', '\\begin{samepage}'))
      grouping_changes = true
    end
    result:insert(block)
    if grouping_changes and text:match('^Location%.') then
      result:insert(pandoc.RawBlock('latex', '\\end{samepage}'))
      grouping_changes = false
    end
  end
  if grouping_changes then
    result:insert(pandoc.RawBlock('latex', '\\end{samepage}'))
  end
  return result
end

function Table(el)
  if not FORMAT:match('latex') then return nil end
  local n = #el.colspecs
  local widths = {
    [2] = {0.8, 1.2},
    [3] = {1.4, 0.8, 0.8},
    [4] = {1.05, 0.55, 1.2, 1.2},
    [5] = {1.4, 0.9, 0.9, 0.9, 0.9},
    [6] = {1.4, 1.2, 0.85, 0.85, 0.85, 0.85}
  }
  local spec = {}
  for i, col in ipairs(el.colspecs) do
    local align = col[1] == 'AlignRight' and '\\raggedleft' or '\\raggedright'
    local weight = widths[n] and widths[n][i] or 1
    spec[i] = string.format('>{\\hsize=%.3f\\hsize\\linewidth=\\hsize%s\\arraybackslash}X', weight, align)
  end
  local lines = {
    '\\par\\medskip\\noindent\\begin{minipage}{\\linewidth}\\small',
    '\\setlength{\\tabcolsep}{4pt}\\renewcommand{\\arraystretch}{1.15}',
    '\\begin{tabularx}{\\linewidth}{@{}' .. table.concat(spec) .. '@{}}',
    '\\toprule'
  }
  local function add_rows(rows, bold)
    for _, row in ipairs(rows) do
      local cells = {}
      for _, cell in ipairs(row.cells) do
        assert(cell.row_span == 1 and cell.col_span == 1, 'Response tables must use unmerged cells')
        local value = pandoc.write(pandoc.Pandoc(cell.contents), 'latex'):gsub('%s+$', '')
        table.insert(cells, bold and ('\\textbf{' .. value .. '}') or value)
      end
      table.insert(lines, table.concat(cells, ' & ') .. ' \\\\')
    end
  end
  add_rows(el.head.rows, true)
  table.insert(lines, '\\midrule')
  for _, body in ipairs(el.bodies) do
    add_rows(body.head, false)
    add_rows(body.body, false)
  end
  add_rows(el.foot.rows, false)
  table.insert(lines, '\\bottomrule\\end{tabularx}\\end{minipage}\\par\\medskip')
  return pandoc.RawBlock('latex', table.concat(lines, '\n'))
end
