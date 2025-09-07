def get_index_rank(array, rank):

    indexed_array = [(index, value) for index, value in enumerate(array)]

    sorted_array = sorted(indexed_array, key=lambda x: x[1], reverse=True)

    if rank <= len(sorted_array):
        return sorted_array[rank - 1][0]
    else:
        return None