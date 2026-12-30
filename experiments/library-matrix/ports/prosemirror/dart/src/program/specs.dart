import '../model/model.dart';

const _zero = AttributeSpec(defaultValue: JsonNumber(0), validate: 'number');
const _one = AttributeSpec(defaultValue: JsonNumber(1), validate: 'number');
const _number = AttributeSpec(validate: 'number');
const _string = AttributeSpec(validate: 'string');
const _optionalString = AttributeSpec(
  defaultValue: JsonNull(),
  validate: 'string|null',
);

const nodeSpecs = {
  'doc': NodeSpec(content: 'block+', attrs: {'version': _zero}),
  'paragraph': NodeSpec(content: 'inline*', group: 'block'),
  'blockquote': NodeSpec(content: 'block+', group: 'block', defining: true),
  'horizontal_rule': NodeSpec(group: 'block'),
  'heading': NodeSpec(
    content: '(text | image)*',
    group: 'block',
    attrs: {'level': _one},
    defining: true,
  ),
  'code_block': NodeSpec(
    content: 'text*',
    marks: '',
    group: 'block',
    code: true,
    defining: true,
  ),
  'text': NodeSpec(group: 'inline'),
  'image': NodeSpec(
    inline: true,
    group: 'inline',
    attrs: {'src': _string, 'alt': _optionalString},
  ),
  'hard_break': NodeSpec(
    inline: true,
    group: 'inline',
    linebreakReplacement: true,
  ),
  'ordered_list': NodeSpec(
    content: 'list_item+',
    group: 'block',
    attrs: {'order': _one},
  ),
  'bullet_list': NodeSpec(content: 'list_item+', group: 'block'),
  'list_item': NodeSpec(content: 'paragraph block*', defining: true),
  'table': NodeSpec(content: 'table_row+', group: 'block', isolating: true),
  'table_row': NodeSpec(content: 'table_cell{2,3}'),
  'table_cell': NodeSpec(content: 'block+', isolating: true),
};

const markSpecs = {
  'link': MarkSpec(
    attrs: {'href': _string, 'title': _optionalString},
    inclusive: false,
  ),
  'em': MarkSpec(group: 'format'),
  'strong': MarkSpec(group: 'format'),
  'code': MarkSpec(excludes: 'code format'),
  'comment': MarkSpec(attrs: {'id': _number}, excludes: '', inclusive: false),
};
