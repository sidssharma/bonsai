from shopping_cart import Cart


def test_subtotal_counts_quantity():
    cart = Cart()
    cart.add("pen", 2.00, 3)
    cart.add("book", 10.00)
    assert cart.subtotal() == 16.00


def test_adding_same_item_merges_quantity():
    cart = Cart()
    cart.add("pen", 2.00)
    cart.add("pen", 2.00, 2)
    assert len(cart.items) == 1
    assert cart.items[0].quantity == 3


def test_total_with_discount_and_tax():
    cart = Cart()
    cart.add("book", 10.00, 2)
    assert cart.total(discount_percent=10, tax_percent=5) == 18.90


def test_remove_missing_item_is_noop():
    cart = Cart()
    cart.add("pen", 2.00)
    cart.remove("ghost")
    assert len(cart.items) == 1


def test_negative_quantity_rejected():
    import pytest
    cart = Cart()
    with pytest.raises(ValueError):
        cart.add("pen", 2.00, -1)
