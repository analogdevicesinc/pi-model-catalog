# Input

Three short prompts in the TinyStories register. `python/demo.py` and the DK-E8 image (`boards/alif-e8/run.py`) read `prompt_story.txt` by default. Each file holds one line of plain text; the host tokenizes it.

| file | prompt | tokens |
| --- | --- | ---: |
| `prompt_story.txt` (default) | Once upon a time | 4 |
| `prompt_park.txt` | Tom and his dog ran to the park. The sun was | 12 |
| `prompt_cat.txt` | The cat sat on the mat and looked at the | 10 |

The completions below are greedy, 64 new tokens at most, from `python/demo.py ../input/<file>`. The laptop reference and the device run the same int8 arithmetic, so the device's greedy output matches these unless the top two logits nearly tie at some position.

`prompt_story.txt` is the usual first line of a TinyStories story. Its greedy continuation is a complete story that ends with `<|endoftext|>` after 133 tokens; the first 64:

```
, there was a little girl named Lily. She loved to play outside in the sunshine. One day, she saw a big tree with a hole in it. She wanted to touch it, but she was too small.
Lily's mom came to help her. She said, "Don't worry, Lily. I
```

`prompt_park.txt` stops mid-sentence. Greedy decoding finishes the sentence and then falls into a loop, which small models often do under greedy decoding. Sampled (for example `--temperature 0.7 --top-k 40 --top-p 0.9`), the same prompt gives a different story for each seed. Greedy output:

```
 shining and the sun was shining. Tom and Lily were happy. They ran to the park and saw the sun. They saw the sun and the sun. They saw the sun and the sun. They saw the sun and the sun. They saw the sun and the sun. They saw the sun and the sun. They
```

`prompt_cat.txt` ends on "the". The continuation is a two-sentence story that ends with `<|endoftext|>` after 27 tokens:

```
 cat. The cat was happy and thanked the cat. The cat and the cat became good friends and played together every day.
```

The prompts were written for this entry and are under the licence of its own code, the second block of `LICENSE`.
