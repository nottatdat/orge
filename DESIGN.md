# orge design

## Aim
XGBoost 3.5.0 semantics (CPU, one machine) plus CatBoost's categorical features, written in Blood 0.0.26.
With sampling off, trees should be the same as XGBoost's up to floating-point summation order.

## Modules
One package, `orge`; one namespace per file group.

| Namespace | Holds |
|---|---|
| `num`, `fmt`, `doc`, `io` | numeric helpers and mt19937; number formats; JSON and UBJSON; `.npy`, CSV and LibSVM files |
| `dmatrix` | XGBoost's binary data files |
| `table`, `parquet`, `arrow`, `unpack` | columns by name and their roles, stored numbers, texts as categories, reading in parallel; the two formats; Snappy and LZ4 |
| `binned` | files with bins: the layout, checks, and bins as values |
| `limit` | `max_categories`: which categories count, and their attribute in model files |
| `data`, `codes` | `Matrix` (dense with NaN as missing, or CSR), `Meta` (labels, weights, groups, bounds); labels behind category codes |
| `sketch`, `bins`, `batches` | weighted quantiles; the quantized matrix; building it from batches, in memory or in a mapped file |
| `param` | names, aliases, defaults and ranges of all parameters |
| `obj`, `survival`, `rank`, `metric` | objectives and metrics |
| `tree`, `split`, `sample` | tree arrays; split evaluation with all constraints; row and column sampling |
| `grow`, `single`, `multi`, `exact`, `update`, `linear` | histogram grower: the shared part, and what differs for leaves with one and with several values; exact method; refresh and prune; linear booster |
| `borders`, `ctr`, `leaves`, `symmetric`, `statistics` | CatBoost's borders, target statistics, leaf values and symmetric trees; statistics as columns for the other growers |
| `model`, `native` | the model and XGBoost's formats; orge's own format |
| `predict`, `tops`, `explain`, `dump` | prediction and the first levels of its trees for 32 rows at once; contributions; dumps and importance |
| `report`, `report_page` | a model on one HTML page: the numbers; the page's layout and script |
| `train`, `fit` | one round at a time; whole runs with evaluation, early stopping and cross-validation |

All are below `orge.`.

The CLI and the C ABI library are separate workspace members, because a `main` or an export in a library package
forces capabilities on everything that depends on it.

## Data layout
1M rows x 28 features, 256 bins, one thread, microseconds for one histogram pass:

| Layout | all rows | 25% of rows | 3% of rows |
|---|---|---|---|
| row-major bins, per-feature offsets | 19302 | 5277 | 838 |
| row-major, fixed stride per feature | 14788 | 4040 | 667 |
| row-major, gradients gathered first | 20396 | 5556 | 838 |
| column-major, gradients gathered first | 44748 | 11267 | 1516 |
| partition from the column copy | 922 | 234 | 30 |
| partition from the row-major matrix | 1699 | 1258 | 92 |

Decisions:
- **Bins are row-major in blocks of at most 64 features.** Each block is `rows x width` of `u8`, or `u16` when a
  feature needs more than 256 slots. A block's histogram has one fixed stride, so no offset table is read. Blocks
  keep a wide matrix's histogram in L2 and give wide data its parallel axis.
- **Missing values have their own slot** after the last bin, so the kernel has no branch.
- **A column-major copy** serves partitioning. XGBoost keeps the same two copies.
- **Sparse data** (density below `sparse_threshold`) uses CSR of global bin numbers.
- **Exact histograms are pairs of `f64`**, as in XGBoost, so that trees are equal.
- **With 100,000 rows or more, gradients are rounded to whole numbers of a byte each** (`small`), and a bin has one 64-bit number with both sums. The gain comes from
  the histogram, which takes half the space; reading fewer bytes per row brought nothing by itself. For the split search a strip is turned into `f64` pairs, which is why small data does not gain.
  The numbers are kept as the bits of `f64` values, so both kinds share buffers, and one text of the loops serves both (`grow.Term`).
  - Rounding is random. To the nearest step, thousands of small gradients of a frequent class would all become 0.
  - A tree gets exact gradients if rounding would add more than 1 % to the sum of squares, for example when a few targets are far from the others.
  - The sums of all rows are known before the tree is grown. If they might not fit in 32 bits, there are fewer steps, at least 15.
- **A feature with 129 to 255 slots gets 256**, because any byte is then a valid bin and the loop needs one check for eight features (`grow.add_eight`).
- **Row work is cut into chunks that depend on the row count, never on the thread count.** Partial histograms are
  added in chunk order, so a model is bit-identical at any thread count. XGBoost does not promise this.
- The smaller child is built and the sibling is the parent minus it; the parent's buffer becomes the sibling's.
- Blood has no prefetch. The histogram loop touches the rows of a batch of 32 first and adds them up afterwards, so that the loads overlap.
- **The smallest task has 4096 rows in depth-wise growth and 1024 in loss-guided growth**, which has fewer nodes at hand. It must not depend on
  the nodes that are made together, because with loss-guided growth that depends on the number of threads.
- **Loss-guided growth makes the children of up to 16 waiting nodes ahead** when it has several threads. They are entered into the tree in the usual
  order, so the tree is the same. Not with `colsample_bylevel` or `colsample_bynode`, whose random numbers follow the order in which nodes are made.
- **Only columns that the tree uses get histograms** when fewer than three quarters of a block's columns are in use.

## Data files with named columns
Written from the formats' own descriptions, not from other readers.
- **A file is read by columns, about 2 million cells at a time** (`table.File.read`). Every column of a row group or record batch is one task, which reads its bytes, unpacks and
  decodes them to `f32`. Then these strips of columns go into the row-major matrix, also in parallel, and the next cells use the same memory. So the strips stay in the cache
  that the cores share, and the matrix is almost all the memory that a file takes. Small row groups go together; of large ones, a part of the rows comes at a time, for which
  `parquet.Cursor` remembers the page and the row; and of row groups with many columns, a part of the columns. Columns that nobody asked for are not read.
- **Eight columns by eight rows are turned at once** with SIMD (`turn.blood`), which takes half the time of copying value by value. The same step looks for infinite values.
- **One thread asks for each page of new memory** (`table.touch`). The system hands out memory in pages of 2 MB and clears them; threads that start with the same page at once all clear it.
- **Files are read with `read_at`, not mapped.** If a mapped file gets shorter, the system ends the program.
- **Texts get codes in the order of their first use, as in CSV files**, so the same table gives the same model from any format. With a dictionary, each entry is looked up once.
- **Every encoding ends in one place.** Differences, split bytes and shared beginnings are turned into plain values first, so `table.numbers` is the only conversion, and Arrow uses it too.
- **A query id is read as three parts of 22 bits**, because an `f32` cannot hold 64 bits.
- **CSV is read twice** (`csv.blood`). First, every block of 64 KB counts the line breaks that end a row, 64 bytes at a time, for both cases: that the block starts inside of quotation
  marks, and that it does not. The number of marks in the blocks before says which case holds. So it is known in which row each part of the text starts, and the second pass reads the parts
  straight into the matrix, each with its own `read_at`. This takes it that every mark opens or closes a cell or is doubled. Where a text has others, such as `5" pipe`, the parts do
  not have the rows that were counted, and all is read again with the rows found one after the other. That also happens if there is an error, whose line is then counted.
- **Most numbers in text are read eight digits at a time** (`io.simple`): up to 19 digits as a whole number, times a power of ten as `f64`. That can be wrong by a few units in the last
  place of the `f64`, which matters only if it is that close to the middle between two `f32`. These numbers, and everything that is not just digits with a point, go to `std.num.parse_f32_bytes`.
- **New texts get their codes after each round of parts.** A part knows the texts of the rounds before and numbers others for itself; then these numbers are replaced, in the order of the
  rows. The first round has 8 parts and each further one twice as many, as most texts come early. A small table with a quick hash finds the known texts; if many hash alike, `std.SecureMap` does.
- **Files are not trusted.** Counts are checked against the bytes that are there. Three limits stop small files that claim to be huge: 256 cells per byte of the file, 1024 bytes per
  compressed byte, and 256 bytes of different texts per byte, each with some room for small files.
  A hostile file can thus still use some hundred times its size, which real files with long runs may need. `any_size=1` lifts the first limit.

## Prediction
One forest layout serves a single row and large batches. A node's likelier child follows it in memory, missing values are looked up as an infinity
on the side they go to, and leaves point to themselves, so that 8 rows can walk down a tree together without asking which has arrived.

**From 8 rows on, `tops` takes the first levels of the trees** (from 16 if some trees go deeper): six, or eight of symmetric trees. Each value becomes its rank among the forest's thresholds for that feature, one byte; a split then asks whether a rank
is below another, for 32 rows with one instruction. All questions of a level are asked, and blends pick the answers that count, so nothing depends on where a row goes. What a tree has below is walked as above.
A forest with more than 255 thresholds for a feature or 1024 columns of ranks is cut into groups of trees. `Group.pays` decides by rows, trees and features whether the ranks are worth their cost; for one row they never are.
Ranking has the meaning of `<` on the values, so both ways give the same bits (`tops_tests` compares them with the definition of a tree).

**The mean of several models is one model** (`model.average`): all their trees, with leaves divided by the number of models. The statistics of the models follow each other, and the trees'
features are renumbered. Round `i` holds the trees of round `i` of every model, so a range of the first rounds is the mean of the same rounds. Everything that works with a model therefore works with the mean.

## Safety
- No `std.Unsafe` in the library. Parallel writes go through `par_for_chunks_mut`, whose chunks are disjoint slices.
- Bounds checks stay on. Integer overflow wraps only in kernels marked `@overflow(wrap)`, whose indices are still checked.
- Models and data are untrusted. The loader checks sizes, child links, cycles, indices and ranges, then builds the tree.
- The toolchain has AddressSanitizer, ThreadSanitizer, a guard allocator and a fuzzer (`blood test --asan --tsan --guard --fuzz`).

## Errors
Public functions fail with `orge.Error { message }`. Traps are for bugs only.

## Runs
The caller drives training: `orge.fit.Run.next` does one round, so callbacks and progress output need no hooks. `next_with` takes the
caller's own gradients and `add_score` the caller's own metric. Blood cannot store closures that capture, which rules out the usual list of callbacks.

External memory: the bins lie in one file that is mapped read-only. Every function that reads bins takes that file as a slice.

## Categorical features
- **A target statistic is an extra feature.** It has whole values 0..borders, comes after the original features, and trees split on it like on
  any number. So growers, prediction, dumps and contributions need no second kind of split. `Model.encoder` holds the tables that turn a
  row's categories into these features; prediction computes only those that the trees in use need.
- **A table's key is a 64-bit hash** of the projection's categories, splits and one-hot values, as in CatBoost. Two keys that
  collide share a count; with a million keys the chance of any collision is about 1 in 40 million.
- **Statistics in training follow a random order** (a fold) and see only earlier rows. The final tables hold all rows.
- **`max_categories` is a list of known codes per feature** (`limit.Limit` in the model). Before binning, rare categories become missing and the
  others are numbered from 0, because the bins need small numbers. A finished tree gets the original codes back at once, so trees, dumps and files
  look as without the option, and nothing else has to translate. Prediction makes every unknown code missing in its copy of a row, block by block (`Forest.add_wide`).
  With labels, the model keeps only the labels that count, and their codes are 0, 1, 2 and so on.
- **In a file the limit is the attribute `orge_max_categories`**, such as `255;0:3:1,5,7`: the limit, then feature, number of codes and codes for each feature
  without labels. A file whose attribute does not fit its trees is refused. Without the attribute the file is an ordinary model on the same codes.
- **`min_child_rows` keeps a third number per bin, apart from the pairs of gradient and hessian** (`grow.Column`, `single.Counted`). The default path has its own loops without it, so it costs nothing when it is off.
  With dense bins in memory, rows are counted only for the column of a node's best split (`single.Lazy`, `grow.Grower.settle`). If a child has too few rows, that column is searched again with counts, and the node chooses once more.
  Most splits need not even that: a side whose hessians add up to more than `min_child_rows` times the largest hessian of a row has enough rows.
- **Symmetric trees have their own trainer** (`symmetric`), with column-major bins of one byte. Each candidate keeps its histogram from level to
  level and only the smaller side is added up again. The finished tree is an ordinary `Tree`, so everything after training is shared.
- **The other growers** get the statistics as ready columns, from one random order, before the first round.

## C interface
Handles are checked boxes, so a stale or wrong handle is an error and not a crash. Every function takes plain pointers with lengths.
- **Models and predictors serve any number of threads at once.** Their box holds a reference-counted pointer. A call takes it out only to copy the
  pointer and works without the box, so nobody waits for a prediction. Setting an attribute makes a new model and leaves the old one to the calls that use it.
- **`orge_model_predict_on` keeps the trees packed** in the model's handle, for one range of rounds. Older functions do not make a model keep anything.
- `capi/learn/` has the functions `ol_*` for scikit-learn's methods, which `blood build orge-c` adds; see [learn/DESIGN.md](learn/DESIGN.md).
- `input.blood` finds the right reader for a file and gives each column its purpose, for the command and the Python package alike.
- `capi/files.blood` has reading and writing files, `capi/lib.blood` other data, training and prediction; `capi/functions.blood` evaluation while training, descriptions, slices, dumps and importance.

## Extension points
Gradients come in as a flat `[f32]` of pairs. Device or multi-machine training would replace the histogram builder and the root-sum
reduction; nothing else reads rows.

## Looks complicated, but is needed
Times are from machine B of `bench/notes.md`: 40 rounds of Higgs-1M with 255 leaves, or as stated. More there.

| Code | Why | Measured |
|---|---|---|
| `grow`: children made ahead (`AHEAD_NODES`, `Node.kids`, the `waiting` list) | loss-guided growth has one node at a time, too little for many threads | without it 2.05 -> 4.92 s at 16 threads, 1.99 -> 2.43 s at 6, no difference at 1; same model |
| `grow`: two sizes of the smallest task (`SMALL_PART`, `MIN_PART`), and that they do not depend on the batch | a size that follows the batch would make results depend on the number of threads | 1024 instead of 4096 rows: 1.90 -> 1.66 s at 6 threads loss-guided, but 1.18 -> 1.43 s depth-wise |
| `grow`: children moved one by one into the queue, not in a loop over `[left, right]` | the list copies rows and histograms | 5.17 -> 3.23 s at 14 threads |
| `grow.NodeState` with two implementations instead of lists of sums for every tree | with one value per leaf, a node needs no memory of its own for sums, bounds and split | lists: california 1.03, 4000 rows 1.07 times as long at 6 threads |
| `grow`: `Used`, `add_some`, `live` strips | no histograms for columns that the tree does not sample | with half the columns, 30 rounds: 2.67 -> 0.93 s at 6 threads (together with children made ahead for sampled columns, and `SMALL_PART`) |
| `grow.add_rows`: 32 rows are touched first, then added | overlapping loads for scattered rows | not measured alone |
| `bins`: rows in blocks of 64 columns | | 16 or 32 columns: 12.8 and 8.7 s, 128 or all: 8.6 and 7.9 s, 64: 7.0 s (2M x 382, 30 rounds, 6 threads) |
| `bins`: bins stored by row and by column | histograms read rows, partitioning reads columns | partitioning from rows takes 1.8 to 5.4 times as long (above) |
| `bins`: `Packed`, `Rare`, `shared_columns` | features that are rarely set share a column; covertype has 54 columns, mostly 0/1 | not measured alone; one of the changes that took covertype from 24.6 to 15.4 s |
| `bins`: `Grid`; `sketch_dense` over neighbouring columns; `fill_columns` 8 at a time | binary search and one read per cache line dominated preparation | 8.6 -> 6.2 s (2M x 382, 6 threads); Higgs-1M 3.54 -> 2.38 s at 1 thread |
| `train`: buffers `column` and `row_values` kept between trees | new pages for every tree | covertype 2.49 -> 2.11 s at 6 threads; with vector leaves 3.33 -> 2.30 s |
| `symmetric`: combinations made and evaluated in one parallel stage; leaf values of all folds together; `gather` and `sample` in blocks | each was serial or had too few tasks | together adult 13.5 -> 6.8 s, kick 39.8 -> 18.2 s at 16 threads (machine A) |
| `symmetric.combine_small`, `Ids.from_codes`, `Index.finished` | numbering without a hash table when few values are possible | kick 103 -> 93 Gcycles, adult 29.5 -> 27.1 at 1 thread |
| `ctr.online_pairs` | statistics in runs | not measured alone |
| `leaves.Estimator.logistic_chunk`: four rows at a time; `CHUNK` = 4096 | vector instructions, enough tasks | not measured alone; another `CHUNK` changes the last bits |
| `predict`: `spread` (missing as infinities), self-looping leaves, doubled feature numbers, `walk_lanes` and `step`, likelier child first, `ALONE` | 8 rows walk together without branches | 1 row, 100 trees of 255 leaves: 14.3 -> 3.13 us; 1000 trees of 1023 leaves: 182 -> 48.7 us |
| `predict`: a second, plain walk (`Forest.odd`) | thresholds that are infinite, which files from outside may have | needed for exactness, not speed |
| `sample`, `num.Mt19937`, `symmetric.Rng` and their odd-looking order of draws | same random numbers as XGBoost and CatBoost | exact comparisons |
| `split`: `f32` and `f64` mixed as they are; `grow.root_sums` adds up the first feature's bins | rounds as XGBoost does | exact comparisons |
| checks in `io`, `model` and `tree` that look redundant | files are untrusted | fuzz tests |
