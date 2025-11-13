import skrub
import pandas as pd
import numpy as np

def main():
    df = pd.DataFrame({"col1" : np.random.randn(100)})
    df["col1"][np.random.randint(low=0, high=100, size=20)] = 0

    var = skrub.var("frame", df)

    nnz_vals = var["col1"].to_numpy().nonzero()
    nnz_count = nnz_vals.skb.apply_func(len)
    too_many_nnz = nnz_count > skrub.as_data_op(10).skb.set_name("Constant: 10")
    fixed = too_many_nnz.skb.if_else(
        var["col1"] / var["col1"].max(),
        var["col1"]
    )


    fixed.skb.draw_graph().open()

if __name__ == "__main__":
    main()