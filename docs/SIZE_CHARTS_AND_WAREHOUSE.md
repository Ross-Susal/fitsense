# Size charts and warehouse

## How a size is chosen
`app/sizing/size_charts.json` lists, per gender and category, the **body** measurement range each size is made for and
which measurements decide it (`dims`, with weights):
- shirts / T-shirts, men: chest (1.0), shoulder width (0.5)
- shirts / T-shirts, women: bust (1.0), waist (0.5), shoulder width (0.3)
- trousers, men: trouser waist (1.0), hip (0.6). Trousers, women: trouser waist (1.0), hip (0.8)

The best size is the one whose range centre is closest to the person (weighted). Then:
1. The main measurement is moved by its typical error (+/-). If the best size changes, the person is **between sizes**:
   confidence is medium (2 sizes) or low (3), and the page says so.
2. The result lists **one size down, the recommended size, one size up**, each with its products from the warehouse.
3. A size whose folder is empty or missing is shown as **out of stock**; the page names the closest available size.
4. Below the smallest or above the largest size is flagged.

**The shipped charts are generic defaults** (trouser size = waist in inches, e.g. 28 = about 71 cm). Replace the numbers
with your own garments' charts. The file is re-read on every request, so no restart is needed.

## Warehouse folders
`products/<male|female>/<shirts|tshirts|trousers>/<size>/<files>`
- Folder names are matched loosely: `T-Shirts`, `tshirts`, `Tees` all work; sizes ignore case.
- Any file counts as a product (image files get thumbnails). Product name = file name without extension.
- Another location: set `FITSENSE_PRODUCTS`. Adding a category needs a matching entry in `size_charts.json`.
