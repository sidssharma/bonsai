from dataclasses import dataclass, field


@dataclass
class Item:
    name: str
    price: float  # price per unit, in dollars
    quantity: int = 1


@dataclass
class Cart:
    items: list[Item] = field(default_factory=list)

    def add(self, name: str, price: float, quantity: int = 1) -> None:
        for item in self.items:
            if item.name == name:
                item.quantity += quantity
                return
        self.items.append(Item(name, price, quantity))

    def remove(self, name: str) -> None:
        self.items = [i for i in self.items if i.name != name]

    def subtotal(self) -> float:
        return sum(i.price for i in self.items)

    def total(self, discount_percent: float = 0.0, tax_percent: float = 0.0) -> float:
        discounted = self.subtotal() * (1 - discount_percent / 100)
        return round(discounted * (1 + tax_percent / 100), 2)
