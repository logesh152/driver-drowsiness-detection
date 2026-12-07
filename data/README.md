# Dataset

Place the four-class drowsiness dataset here:

```
data/
  train/
    Closed/
    Open/
    no_yawn/
    yawn/
  test/
    Closed/
    Open/
    no_yawn/
    yawn/
  val/            (optional)
```

Class folder names are used as labels, so keep them exactly as above.
When `data/val` is absent, 15% of `data/train` is held out for validation.

Source: https://drive.google.com/file/d/1Rj0EYgDy0sy7jc7-KXvQiHwpqA0Dzj__/view

Image files are not committed to version control.
