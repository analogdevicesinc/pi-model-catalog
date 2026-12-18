# Demo inputs

Ten images ship with this entry: the ImageNet-classification gallery shared across this catalog's classifier entries, byte-identical in every one of them. All ten come from Pexels and carry the [Pexels licence](https://www.pexels.com/license/): free for commercial use, no attribution required. The photographers are credited below anyway.

| File | Scene | Photo | Photographer |
|------|-------|-------|--------------|
| burger-fries.jpg | plate of grilled meat, fries, roasted tomato and onion | [Pexels 36442208](https://www.pexels.com/photo/delicious-grilled-meat-with-fries-on-a-plate-36442208/) | [Cromwell Ken](https://www.pexels.com/@cromwell-ken-71366571/) |
| elephant.jpg | African elephant close-up in green vegetation | [Pexels 33524072](https://www.pexels.com/photo/majestic-african-elephant-in-natural-habitat-33524072/) | [Skylight Views](https://www.pexels.com/@skylight-views-2151863365/) |
| ginger-cat.jpg | ginger tabby cat portrait | [Pexels 34634567](https://www.pexels.com/photo/close-up-portrait-of-a-ginger-tabby-cat-34634567/) | [Anderson Martins](https://www.pexels.com/@anderson-martinsz/) |
| golden-retriever.jpg | golden retriever puppy sitting outdoors | [Pexels 33757042](https://www.pexels.com/photo/adorable-golden-retriever-puppy-sitting-outdoors-33757042/) | [Haberdoedas Photography](https://www.pexels.com/@haberdoedas/) |
| mountain.jpg | snow-capped peaks under a clear sky, Spiti Valley | [Pexels 30255572](https://www.pexels.com/photo/stunning-snow-capped-peaks-in-spiti-valley-30255572/) | [Dhruv Jangid](https://www.pexels.com/@dhruv-jangid-2945224/) |
| puppy.jpg | brown-and-white puppy outdoors | [Pexels 35445396](https://www.pexels.com/photo/adorable-brown-and-white-puppy-outdoors-35445396/) | [AMIT KUMAR](https://www.pexels.com/@musstashy/) |
| sports-car.jpg | red sports car, close three-quarter view | [Pexels 17377918](https://www.pexels.com/photo/super-car-wallpaper-17377918/) | [Julian Largo](https://www.pexels.com/@julian-largo-622163228/) |
| sushi.jpg | sushi plates shot from above | [Pexels 3298057](https://www.pexels.com/photo/photo-of-food-on-plates-3298057/) | [cottonbro studio](https://www.pexels.com/@cottonbro/) |
| tabby-cat.jpg | orange tabby cat, shallow focus | [Pexels 1188996](https://www.pexels.com/photo/shallow-focus-photography-of-orange-tabby-cat-1188996/) | [K U N A L](https://www.pexels.com/@sparrow/) |
| zebra.jpg | zebra head-on portrait | [Pexels 14471653](https://www.pexels.com/photo/zebra-14471653/) | [Gabriele Brancati](https://www.pexels.com/@gabriele-brancati-32566116/) |

`golden-retriever.jpg` is what `python/demo.py` runs with no argument.

None of these ten photographs is in the int8 calibration set. The shipped int8 programs are calibrated on 200 Open Images V7 photographs (CC BY 2.0), credited in this entry's `NOTICE`.

Replace any of these with your own RGB image. The demo handles arbitrary sizes: it applies timm's eval transform for this checkpoint, resize shortest side to 256 then centre-crop 224x224.
