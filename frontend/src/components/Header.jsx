import { CartIcon, MenuIcon, MtsMark } from "./BrandMarks";

const SHOP = "https://energytool.mts.ru/shop";
const HOME = "https://energytool.mts.ru/";

export default function Header({ onMenu }) {
  return (
    <header className="topbar">
      <div className="topbar-side">
        <button className="icon-button menu-button" type="button" aria-label="Открыть список диалогов" onClick={onMenu}>
          <MenuIcon />
        </button>
        <a className="brand" href={HOME} target="_blank" rel="noreferrer">
          <MtsMark />
          <span className="brand-name">ENERGYTOOL</span>
        </a>
        <nav className="topnav" aria-label="Разделы сайта">
          <a href={HOME} target="_blank" rel="noreferrer">Услуги</a>
          <a href={SHOP} target="_blank" rel="noreferrer">Магазин</a>
        </nav>
      </div>
      <div className="topbar-side">
        <a className="icon-button cart-link" href={SHOP} target="_blank" rel="noreferrer" aria-label="Корзина магазина">
          <CartIcon />
        </a>
        <a className="login-button" href={SHOP} target="_blank" rel="noreferrer">Войти</a>
      </div>
    </header>
  );
}
